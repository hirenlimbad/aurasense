#!/usr/bin/env python3
"""
Suite 2 Benchmark: Evaporation & Volatility Accuracy (Scaffold-Split + Strict ML)
=================================================================================
Evaluates Stage 1 physical evaporation & volatility without data leakage or lookup bypasses:
  Part A1: 5-Fold Bemis-Murcko Scaffold-Grouped Cross-Validation of the Stage 1
           Physical Escape Predictor on `master_physical_escape_dataset.csv`
           (zero scaffold overlap between train and test folds).
  Part A2: External Unseen Validation on organic molecules from Mayhew et al. (2022)
           not present in `master_physical_escape_dataset.csv` with experimental VP & BP.
  Part B:  Time-resolved evaporation & sensory persistence on 25 Odorants + 15 Non-Odorants
           with `use_empirical_refs=False` (no `_EMPIRICAL_PHYS_REFS` lookup bypass),
           fine logarithmic early time grid (eliminating 0.12h clamping artifacts),
           and like-for-like sensory persistence `t_OAV<1` tiering (`<12h / 12-96h / >96h`).

Saves:
  - /d-drive/research work/odour/full_benchmarking/bench2.json
  - /d-drive/research work/odour/full_benchmarking/benchmark_results_suite2.md
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pyrfume
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

RDLogger.DisableLog("rdApp.*")

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
for p in [
    WORKSPACE_ROOT,
    WORKSPACE_ROOT / "v3_stage1",
    WORKSPACE_ROOT / "v3_stage1" / "models",
    WORKSPACE_ROOT / "v3_stage3",
]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from v3_stage1.models.escape_predictor import (
    DeterministicPhysicalRegressor,
    MoleculeFeaturizer,
    compute_clausius_prior,
)
from v3_stage1.physics.stage1_simulator import Stage1MasterSimulator
from v3_stage3.models.odour_thresholds import get_odor_detection_threshold

BENCH_DIR = WORKSPACE_ROOT / "full_benchmarking"
BENCH2_JSON = BENCH_DIR / "bench2.json"
REPORT_MD = BENCH_DIR / "benchmark_results_suite2.md"
MASTER_CSV = WORKSPACE_ROOT / "v3_stage1" / "data" / "master_physical_escape_dataset.csv"

ODORANT_25 = [
    # Top (< 12h)
    ("Ethyl Acetate", "CCOC(C)=O", 1.5, "Top"),
    ("Ethyl Butyrate", "CCCC(=O)OCC", 2.0, "Top"),
    ("Hexanal", "CCCCCC=O", 3.0, "Top"),
    ("Isoamyl Acetate", "CC(=O)OCCC(C)C", 4.0, "Top"),
    ("Alpha-Pinene", "CC1=CCC2CC1C2(C)C", 4.0, "Top"),
    ("(R)-Limonene", "CC1=CC[C@@H](CC1)C(=C)C", 8.0, "Top"),
    ("Octanal", "CCCCCCCC=O", 8.0, "Top"),
    ("Eucalyptol", "CC1(C2CCC(O1)(CC2)C)C", 8.0, "Top"),
    ("Linalyl Acetate", "CC(=CCCC(C)(C=C)OC(=O)C)C", 12.0, "Top"),
    # Heart (12h - 96h)
    ("L-Menthol", "CC1CCC(C(C1)O)C(C)C", 14.0, "Heart"),
    ("Linalool", "CC(=CCC[C@@](C)(C=C)O)C", 18.0, "Heart"),
    ("2-Phenylethanol", "c1ccccc1CCO", 24.0, "Heart"),
    ("Citral", "CC(=CCC/C(=C/C=O)/C)C", 24.0, "Heart"),
    ("Geraniol", "CC(C)=CCCC(C)=CCO", 48.0, "Heart"),
    ("Beta-Caryophyllene", "CC1=CCCC(=C)[C@H]2CC(C)(C)[C@@H]2CC1", 48.0, "Heart"),
    ("Cinnamaldehyde", "O=C/C=C/c1ccccc1", 48.0, "Heart"),
    ("Eugenol", "COC1=C(C=CC(=C1)CC=C)O", 72.0, "Heart"),
    ("Alpha-Ionone", "CC1=CCCC(C1/C=C/C(=O)C)(C)C", 80.0, "Heart"),
    # Base (> 96h)
    ("Hedione", "CCCCCC1C(CC(=O)1)CC(=O)OC", 180.0, "Base"),
    ("Ethyl Maltol", "CCc1occc(=O)c1O", 200.0, "Base"),
    ("Cedrol", "CC1CCC2C13CCC(C2(C)C)(CC3)O", 300.0, "Base"),
    ("Coumarin", "C1=CC=C2C(=C1)C=CC(=O)O2", 380.0, "Base"),
    ("Vanillin", "COC1=C(C=CC(=C1)C=O)O", 400.0, "Base"),
    ("Ambroxan", "CC1(CCCC2(C1CCC3(C2CCC(O3)(C)C)C)C)C", 450.0, "Base"),
    ("Ethylene Brassylate", "O=C1CCCCCCCCCCC(=O)OCCO1", 500.0, "Base"),
]

# Tightened physically consistent 24h remaining mass intervals
NON_ODORANT_15 = [
    ("Water", "O", "volatile_non_odorant", 0.0, 0.05),
    ("Perfluorohexane", "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", "volatile_non_odorant", 0.0, 0.05),
    ("Ethylene Glycol", "OCCO", "semi_volatile_carrier", 0.0, 0.35),
    ("Propylene Glycol", "CC(O)CO", "semi_volatile_carrier", 0.0, 0.35),
    ("Dipropylene Glycol", "CC(O)COCC(C)O", "slow_carrier", 0.15, 0.85),
    ("Glycerol", "OCC(O)CO", "non_volatile_carrier", 0.85, 1.00),
    ("Triethyl Citrate", "CCOC(=O)CC(O)(C(=O)OCC)CC(=O)OCC", "non_volatile_carrier", 0.85, 1.00),
    ("Diethyl Phthalate", "CCOC(=O)c1ccccc1C(=O)OCC", "non_volatile_carrier", 0.80, 1.00),
    ("Isopropyl Myristate", "CCCCCCCCCCCCCC(=O)OC(C)C", "non_volatile_carrier", 0.85, 1.00),
    ("Tetraethylene Glycol", "OCCOCCOCCOCCO", "non_volatile_carrier", 0.90, 1.00),
    ("Squalane", "CC(C)CCCC(C)CCCC(C)CCCCC(C)CCCC(C)CCCC(C)C", "non_volatile_lipid", 0.95, 1.00),
    ("Palmitic Acid", "CCCCCCCCCCCCCCCC(=O)O", "non_volatile_lipid", 0.95, 1.00),
    ("Stearic Acid", "CCCCCCCCCCCCCCCCCC(=O)O", "non_volatile_lipid", 0.95, 1.00),
    ("Urea", "NC(N)=O", "non_volatile_solid", 0.90, 1.00),
    ("Sucrose", "OCC1OC(OC2(CO)OC(CO)C(O)C2O)C(O)C(O)C1O", "non_volatile_solid", 0.95, 1.00),
]


def _is_organic(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    syms = {a.GetSymbol() for a in mol.GetAtoms()}
    if not ("C" in syms and syms.issubset({"C", "H", "O", "N", "S", "F", "Cl", "Br", "I", "P"})):
        return False
    if any(a.GetNumRadicalElectrons() > 0 or a.GetFormalCharge() != 0 for a in mol.GetAtoms()):
        return False
    mol_h = Chem.AddHs(mol)
    return (sum(a.GetAtomicNum() for a in mol_h.GetAtoms()) % 2) == 0


def evaluate_scaffold_cv_part_a() -> Dict[str, Any]:
    """5-Fold Bemis-Murcko Scaffold-Grouped CV matching train_escape_predictor.py filtering."""
    df = pd.read_csv(MASTER_CSV)
    df = df[(df["mw"] <= 450.0) & df["log_vp_mmHg"].notna() & df["bp_celsius"].notna()].copy()
    df = df[
        (df["bp_celsius"] >= 0.0)
        & (df["bp_celsius"] <= 500.0)
        & (df["log_vp_mmHg"] >= -8.0)
        & (df["log_vp_mmHg"] <= 4.0)
    ].copy()

    featurizer = MoleculeFeaturizer()
    rows = []
    feats = []
    for _, r in df.iterrows():
        smi = str(r["smiles"])
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        f = featurizer.featurize_mol(mol)
        scaff = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        if not scaff:
            # Group acyclic molecules by carbon-count + functional motif so GroupKFold can split them cleanly
            scaff = f"ACYCLIC_C{sum(1 for a in mol.GetAtoms() if a.GetSymbol() == 'C')}_HET{sum(1 for a in mol.GetAtoms() if a.GetSymbol() not in ('C', 'H'))}"
        feats.append(f)
        rows.append({
            "smiles": smi,
            "bp": float(r["bp_celsius"]),
            "vp": float(r["log_vp_mmHg"]),
            "scaff": scaff,
        })

    X = np.vstack(feats).astype(np.float32)
    y_bp = np.array([r["bp"] for r in rows], dtype=np.float32)
    y_vp = np.array([r["vp"] for r in rows], dtype=np.float32)
    groups = np.array([r["scaff"] for r in rows])

    # Purge Clausius-Clapeyron outliers identically to train_escape_predictor.py
    cc_upper = compute_clausius_prior(y_bp) + 0.35
    valid = y_vp <= cc_upper
    X, y_bp, y_vp, groups = X[valid], y_bp[valid], y_vp[valid], groups[valid]

    gkf = GroupKFold(n_splits=5)
    oof_bp = np.zeros_like(y_bp)
    oof_vp = np.zeros_like(y_vp)

    for tr_idx, te_idx in gkf.split(X, y_vp, groups=groups):
        # Train BP regressor strictly on training scaffolds
        bp_reg = DeterministicPhysicalRegressor("bp_celsius", max_iter=500, learning_rate=0.05, min_samples_leaf=6, random_state=42)
        bp_reg.fit(X[tr_idx], y_bp[tr_idx])
        bp_hat_tr, _ = bp_reg.predict(X[tr_idx])
        bp_hat_te, _ = bp_reg.predict(X[te_idx])
        oof_bp[te_idx] = bp_hat_te

        # Train VP regressor using in-fold predicted BP + Clausius prior
        X_tr_vp = np.column_stack([X[tr_idx], bp_hat_tr, compute_clausius_prior(bp_hat_tr)]).astype(np.float32)
        X_te_vp = np.column_stack([X[te_idx], bp_hat_te, compute_clausius_prior(bp_hat_te)]).astype(np.float32)
        vp_reg = DeterministicPhysicalRegressor("log_vp_mmHg", max_iter=500, learning_rate=0.05, min_samples_leaf=6, random_state=42)
        vp_reg.fit(X_tr_vp, y_vp[tr_idx])
        vp_hat_te, _ = vp_reg.predict(X_te_vp)
        oof_vp[te_idx] = vp_hat_te

    return {
        "n_molecules": int(len(y_vp)),
        "n_unique_scaffolds": int(len(set(groups))),
        "vp_mae": float(mean_absolute_error(y_vp, oof_vp)),
        "vp_r2": float(r2_score(y_vp, oof_vp)),
        "vp_spearman": float(spearmanr(y_vp, oof_vp).statistic),
        "bp_mae": float(mean_absolute_error(y_bp, oof_bp)),
        "bp_r2": float(r2_score(y_bp, oof_bp)),
        "bp_spearman": float(spearmanr(y_bp, oof_bp).statistic),
    }


def evaluate_external_mayhew_part_a(sim: Stage1MasterSimulator) -> Dict[str, Any]:
    """Evaluates frozen production Stage 1 model on completely unseen organic molecules from Mayhew 2022."""
    master = pd.read_csv(MASTER_CSV)
    master_cans = {
        Chem.MolToSmiles(Chem.MolFromSmiles(str(s)), isomericSmiles=False)
        for s in master["smiles"].dropna()
        if Chem.MolFromSmiles(str(s)) is not None
    }
    b1 = pyrfume.load_data("mayhew_2022/behavior_1.csv").reset_index()
    vp_records, bp_records = [], []
    seen_vp, seen_bp = set(), set()
    for _, row in b1.iterrows():
        smi = str(row["Stimulus"])
        if not _is_organic(smi):
            continue
        mol = Chem.MolFromSmiles(smi)
        can = Chem.MolToSmiles(mol, isomericSmiles=False)
        if can in master_cans:
            continue
        props = sim.escape_predictor.predict_molecule(smi)
        exp_vp = row.get("vapor.pressure.experimental")
        exp_bp = row.get("boiling.point.experimental")
        if pd.notna(exp_vp) and float(exp_vp) > 0.0 and can not in seen_vp:
            seen_vp.add(can)
            vp_records.append({
                "smiles": smi,
                "exp_log_vp_mmHg": float(np.log10(float(exp_vp))),
                "pred_log_vp_mmHg": float(props["log_vp_mmHg"]["pred"]),
            })
        if pd.notna(exp_bp) and can not in seen_bp:
            seen_bp.add(can)
            bp_records.append({
                "smiles": smi,
                "exp_bp_celsius": float(exp_bp),
                "pred_bp_celsius": float(props["bp_celsius"]["pred"]),
            })

    out: Dict[str, Any] = {"n_vp": len(vp_records), "n_bp": len(bp_records)}
    if vp_records:
        evp = [r["exp_log_vp_mmHg"] for r in vp_records]
        pvp = [r["pred_log_vp_mmHg"] for r in vp_records]
        out["vp_mae"] = float(mean_absolute_error(evp, pvp))
        out["vp_spearman"] = float(spearmanr(evp, pvp).statistic) if len(vp_records) >= 3 else np.nan
    if bp_records:
        ebp = [r["exp_bp_celsius"] for r in bp_records]
        pbp = [r["pred_bp_celsius"] for r in bp_records]
        out["bp_mae"] = float(mean_absolute_error(ebp, pbp))
        out["bp_spearman"] = float(spearmanr(ebp, pbp).statistic) if len(bp_records) >= 3 else np.nan
    return out


def simulate_evaporation_curve(
    sim: Stage1MasterSimulator,
    name: str,
    smi: str,
    time_grid: List[float],
    use_empirical_odt_table: bool = False,
    use_non_odorant_rules: bool = False,
) -> Dict[str, Any]:
    res = sim.simulate_formula(
        [(name, 1.0, smi)],
        substrate="blotter",
        time_points_hours=time_grid,
        temp_celsius=22.0,
    )
    props = sim.featurize_single_molecule(smi)
    rem_by_t = {}
    oav_by_t = {}
    max_oav_qsar = 0.0
    max_oav_prod = 0.0

    odt_qsar = get_odor_detection_threshold(
        name, smiles=smi, use_empirical_table=False, use_non_odorant_rules=False
    )
    odt_prod = get_odor_detection_threshold(
        name, smiles=smi, use_empirical_table=use_empirical_odt_table, use_non_odorant_rules=use_non_odorant_rules
    )

    m0 = max(1e-9, float(res["snapshots"][0.0]["components"][name].get("mass_remaining_mg", 1.0)))
    for t in time_grid:
        c = res["snapshots"][t]["components"][name]
        rem_by_t[t] = float(c.get("mass_remaining_mg", 0.0)) / m0
        log_c = float(c["mucus_log10_c"])
        oav_q = 10.0 ** (log_c - odt_qsar)
        oav_p = 10.0 ** (log_c - odt_prod)
        oav_by_t[t] = oav_p
        if oav_q > max_oav_qsar:
            max_oav_qsar = oav_q
        if oav_p > max_oav_prod:
            max_oav_prod = oav_p

    # Half-life t50 (linear interpolation on fine logarithmic grid)
    t50 = float(time_grid[-1])
    for i in range(1, len(time_grid)):
        t0, t1 = time_grid[i - 1], time_grid[i]
        r0, r1 = rem_by_t[t0], rem_by_t[t1]
        if r1 <= 0.50 <= r0 and abs(r0 - r1) > 1e-9:
            t50 = t0 + (0.50 - r0) / (r1 - r0) * (t1 - t0)
            break
        elif r1 <= 0.50:
            t50 = t1
            break

    # Sensory persistence time t_OAV<1 (time when OAV drops below 1.0 after initial bloom)
    t_oav1 = float(time_grid[-1])
    peak_idx = max(range(len(time_grid)), key=lambda idx: oav_by_t[time_grid[idx]])
    if oav_by_t[time_grid[peak_idx]] < 1.0:
        t_oav1 = 0.0
    else:
        for i in range(max(1, peak_idx + 1), len(time_grid)):
            t0, t1 = time_grid[i - 1], time_grid[i]
            o0, o1 = max(1e-12, oav_by_t[t0]), max(1e-12, oav_by_t[t1])
            if o1 < 1.0 <= o0:
                l0, l1 = np.log10(o0), np.log10(o1)
                if abs(l0 - l1) > 1e-9:
                    t_oav1 = t0 + (0.0 - l0) / (l1 - l0) * (t1 - t0)
                else:
                    t_oav1 = t1
                break

    return {
        "pred_log_vp_mmHg": float(np.log10(max(1e-12, props["p_vap_mmhg"]))),
        "pred_bp_celsius": float(props["bp_celsius"]),
        "rem_1h": rem_by_t.get(1.0, np.nan),
        "rem_4h": rem_by_t.get(4.0, np.nan),
        "rem_24h": rem_by_t.get(24.0, np.nan),
        "t50_hours": float(t50),
        "t_oav1_hours": float(t_oav1),
        "max_oav_qsar": float(max_oav_qsar),
        "max_oav_prod": float(max_oav_prod),
    }


def main():
    t_start = time.time()
    print("Running Suite 2 Part A1: 5-Fold Bemis-Murcko Scaffold CV...")
    part_a_scaff = evaluate_scaffold_cv_part_a()

    # Strictly disable hardcoded physical lookup overrides
    sim = Stage1MasterSimulator(device="cpu", use_empirical_refs=False)
    print("Running Suite 2 Part A2: External unseen Mayhew 2022 organic molecules...")
    part_a_ext = evaluate_external_mayhew_part_a(sim)

    # Fine logarithmic early grid up to 600h (eliminates 0.12h clamping)
    time_grid = [
        0.0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.15, 0.25, 0.5, 1.0,
        2.0, 4.0, 8.0, 12.0, 24.0, 48.0, 96.0, 200.0, 400.0, 600.0,
    ]

    odorant_rows = []
    for name, smi, tgsc_hr, tier in ODORANT_25:
        ev = simulate_evaporation_curve(
            sim, name, smi, time_grid,
            use_empirical_odt_table=False, use_non_odorant_rules=False,
        )
        # Like-for-like classification using TGSC's actual hours thresholds (<12h Top, 12-96h Heart, >96h Base) on t_OAV<1
        t_pers = ev["t_oav1_hours"]
        if t_pers < 12.0:
            pred_tier = "Top"
        elif t_pers <= 96.0:
            pred_tier = "Heart"
        else:
            pred_tier = "Base"
        odorant_rows.append({
            "name": name,
            "smiles": smi,
            "group": "odorant",
            "tgsc_substantivity_hr": tgsc_hr,
            "tier": tier,
            "pred_tier": pred_tier,
            "tier_ok": (pred_tier == tier),
            **ev,
        })

    non_odorant_rows = []
    for name, smi, cls_name, rem_min, rem_max in NON_ODORANT_15:
        ev = simulate_evaporation_curve(
            sim, name, smi, time_grid,
            use_empirical_odt_table=False, use_non_odorant_rules=True,
        )
        rem24 = ev["rem_24h"]
        evap_ok = (rem_min <= rem24 <= rem_max)
        non_odorant_rows.append({
            "name": name,
            "smiles": smi,
            "group": "non_odorant",
            "evap_class": cls_name,
            "expected_24h_rem_range": [rem_min, rem_max],
            "evap_ok": evap_ok,
            "oav_below_1_qsar": (ev["max_oav_qsar"] < 1.0),
            "oav_below_1_rules": (ev["max_oav_prod"] < 1.0),
            **ev,
        })

    BENCH2_JSON.write_text(json.dumps({
        "part_a_scaffold_cv": part_a_scaff,
        "part_a_external_mayhew": {k: v for k, v in part_a_ext.items() if k != "records"},
        "part_b_odorants": odorant_rows,
        "part_b_non_odorants": non_odorant_rows,
    }, indent=2))

    tgsc_vals = [r["tgsc_substantivity_hr"] for r in odorant_rows]
    t50_vals = [r["t50_hours"] for r in odorant_rows]
    toav_vals = [r["t_oav1_hours"] for r in odorant_rows]

    rho_t50 = float(spearmanr(tgsc_vals, t50_vals).statistic)
    log_r_t50 = float(pearsonr(np.log10(tgsc_vals), np.log10(np.maximum(1e-4, t50_vals))).statistic)
    rho_toav = float(spearmanr(tgsc_vals, toav_vals).statistic)
    log_r_toav = float(pearsonr(np.log10(tgsc_vals), np.log10(np.maximum(1e-4, toav_vals))).statistic)
    tier_acc = sum(1 for r in odorant_rows if r["tier_ok"]) / len(odorant_rows)

    non_odor_evap_acc = sum(1 for r in non_odorant_rows if r["evap_ok"]) / len(non_odorant_rows)
    non_odor_oav_qsar_acc = sum(1 for r in non_odorant_rows if r["oav_below_1_qsar"]) / len(non_odorant_rows)
    non_odor_oav_rules_acc = sum(1 for r in non_odorant_rows if r["oav_below_1_rules"]) / len(non_odorant_rows)

    elapsed = time.time() - t_start

    lines: List[str] = []
    lines.append("# AuraSense Benchmark Report: Suite 2 (Evaporation Accuracy — Scaffold-Split & Strict ML)")
    lines.append("")
    lines.append(f"- **Runtime:** {elapsed:.2f}s (CPU, `Stage1MasterSimulator(use_empirical_refs=False)`, `22°C` blotter)")
    lines.append(f"- **Protocol Fixes Applied:** Zero in-sample CSV leakage (5-fold Bemis-Murcko scaffold CV + external unseen Mayhew 2022 organics), `_EMPIRICAL_PHYS_REFS` disabled, fine early grid (`0.005h`), like-for-like TGSC sensory persistence $t_{{\\text{{OAV}}<1}}$ tiering (`<12h / 12–96h / >96h`).")
    lines.append(f"- **Dataset saved:** `full_benchmarking/bench2.json`")
    lines.append("")
    lines.append("## Part A1: 5-Fold Bemis-Murcko Scaffold-Grouped CV (`master_physical_escape_dataset.csv`)")
    lines.append("")
    lines.append(f"- **Evaluated Molecules:** {part_a_scaff['n_molecules']} | **Unique Scaffold Groups:** {part_a_scaff['n_unique_scaffolds']}")
    lines.append("")
    lines.append("| Metric | Scaffold-CV Value |")
    lines.append("| :--- | ---: |")
    lines.append(f"| **Vapor Pressure $\\log_{{10}}(P_{{\\text{{vap}}}}/\\text{{mmHg}})$ MAE** | {part_a_scaff['vp_mae']:.3f} |")
    lines.append(f"| **Vapor Pressure $R^2$** | {part_a_scaff['vp_r2']:.4f} |")
    lines.append(f"| **Vapor Pressure Spearman $\\rho$** | {part_a_scaff['vp_spearman']:.4f} |")
    lines.append(f"| **Boiling Point (°C) MAE** | {part_a_scaff['bp_mae']:.2f} °C |")
    lines.append(f"| **Boiling Point $R^2$** | {part_a_scaff['bp_r2']:.4f} |")
    lines.append("")

    if part_a_ext.get("n_vp", 0) > 0 or part_a_ext.get("n_bp", 0) > 0:
        lines.append(f"## Part A2: External Unseen Organic Test Set (Mayhew 2022, N_VP = {part_a_ext.get('n_vp', 0)}, N_BP = {part_a_ext.get('n_bp', 0)})")
        lines.append("")
        lines.append("| Metric | External Test Value |")
        lines.append("| :--- | ---: |")
        if "vp_mae" in part_a_ext:
            lines.append(f"| **Vapor Pressure $\\log_{{10}}(P_{{\\text{{vap}}}}/\\text{{mmHg}})$ MAE (N={part_a_ext['n_vp']})** | {part_a_ext['vp_mae']:.3f} |")
            lines.append(f"| **Vapor Pressure Spearman $\\rho$** | {part_a_ext['vp_spearman']:.4f} |")
        if "bp_mae" in part_a_ext:
            lines.append(f"| **Boiling Point (°C) MAE (N={part_a_ext['n_bp']})** | {part_a_ext['bp_mae']:.2f} °C |")
            lines.append(f"| **Boiling Point Spearman $\\rho$** | {part_a_ext['bp_spearman']:.4f} |")
        lines.append("")

    lines.append("## Part B: Time-Resolved Evaporation & Sensory Persistence (25 Odorants + 15 Non-Odorants)")
    lines.append("")
    lines.append("| Subset | N | Metric | Result |")
    lines.append("| :--- | ---: | :--- | ---: |")
    lines.append(f"| **Odorants (Mass Half-Life)** | 25 | Spearman $\\rho$ ($t_{{50}}$ vs. TGSC hours) | **{rho_t50:.4f}** |")
    lines.append(f"| **Odorants (Mass Log-Scale)** | 25 | Pearson $r$ ($\\log_{{10}} t_{{50}}$ vs. $\\log_{{10}}$ TGSC) | **{log_r_t50:.4f}** |")
    lines.append(f"| **Odorants (Sensory Persistence)** | 25 | Spearman $\\rho$ ($t_{{\\text{{OAV}}<1}}$ QSAR vs. TGSC hours) | **{rho_toav:.4f}** |")
    lines.append(f"| **Odorants (Sensory Log-Scale)** | 25 | Pearson $r$ ($\\log_{{10}} t_{{\\text{{OAV}}<1}}$ vs. $\\log_{{10}}$ TGSC) | **{log_r_toav:.4f}** |")
    lines.append(f"| **Odorants (Like-for-Like Tier)** | 25 | Tier Accuracy on $t_{{\\text{{OAV}}<1}}$ (`<12h / 12–96h / >96h`) | **{tier_acc*100:.1f}%** ({sum(r['tier_ok'] for r in odorant_rows)}/25) |")
    lines.append(f"| **Non-Odorants (Evaporation)** | 15 | 24h Remaining Mass in Expected Range | **{non_odor_evap_acc*100:.1f}%** ({sum(r['evap_ok'] for r in non_odorant_rows)}/15) |")
    lines.append(f"| **Non-Odorants (Strict QSAR Gate)** | 15 | Sub-Threshold (`max OAV < 1.0`, rules OFF) | **{non_odor_oav_qsar_acc*100:.1f}%** ({sum(r['oav_below_1_qsar'] for r in non_odorant_rows)}/15) |")
    lines.append(f"| **Non-Odorants (Hybrid Rule Gate)** | 15 | Sub-Threshold (`max OAV < 1.0`, rules ON) | **{non_odor_oav_rules_acc*100:.1f}%** ({sum(r['oav_below_1_rules'] for r in non_odorant_rows)}/15) |")
    lines.append("")

    lines.append("### Odorant Evaporation & Sensory Persistence Details (25 Molecules)")
    lines.append("")
    lines.append("| Molecule | TGSC Tier | TGSC (h) | Sim $t_{50}$ (h) | Sim $t_{\\text{OAV}<1}$ (h) | Rem 1h | Rem 24h | Pred Tier |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |")
    for r in odorant_rows:
        lines.append(
            f"| {r['name']} | {r['tier']} | {r['tgsc_substantivity_hr']:.1f} | {r['t50_hours']:.3f} | "
            f"{r['t_oav1_hours']:.2f} | {r['rem_1h']*100:.1f}% | {r['rem_24h']*100:.1f}% | "
            f"{r['pred_tier']} {'✓' if r['tier_ok'] else '✗'} |"
        )
    lines.append("")

    lines.append("### Non-Odorant Evaporation & Threshold Details (15 Molecules)")
    lines.append("")
    lines.append("| Molecule | Class | Rem 1h | Rem 24h | Exp 24h Range | Evap OK | Max OAV (QSAR) | Max OAV (Rules) |")
    lines.append("| :--- | :--- | ---: | ---: | :--- | :---: | ---: | ---: |")
    for r in non_odorant_rows:
        rng = f"[{r['expected_24h_rem_range'][0]*100:.0f}%, {r['expected_24h_rem_range'][1]*100:.0f}%]"
        lines.append(
            f"| {r['name']} | `{r['evap_class']}` | {r['rem_1h']*100:.1f}% | {r['rem_24h']*100:.1f}% | "
            f"{rng} | {'✓' if r['evap_ok'] else '✗'} | {r['max_oav_qsar']:.2e} ({'✓' if r['oav_below_1_qsar'] else '✗'}) | "
            f"{r['max_oav_prod']:.2e} ({'✓' if r['oav_below_1_rules'] else '✗'}) |"
        )
    lines.append("")

    REPORT_MD.write_text("\n".join(lines))
    print(f"Wrote Suite 2 report to {REPORT_MD}")


if __name__ == "__main__":
    main()
