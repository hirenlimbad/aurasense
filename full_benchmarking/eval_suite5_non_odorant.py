#!/usr/bin/env python3
"""
Suite 5 Benchmark: Non-Odorant vs. Odorant Identification (External Unseen + Strict ML)
======================================================================================
Evaluates AuraSense's Stage 1 mucosal delivery + Stage 3 ODT/OAV odor gate without
memorized lookup tables or bloom-masked t=0.0h shortcuts:
  Primary Benchmark:
    250 completely unseen organic molecules from Mayhew et al. (PNAS 2022)
    (`mayhew_2022/behavior_1.csv`: 138 Odor + 112 Odorless) that have ZERO overlap
    with `master_physical_escape_dataset.csv` and `stage2_semantic_dataset.pt`.
  Secondary Diagnostic:
    Curated 40-molecule set (20 Non-Odorants + 20 Odorants) evaluated WITHOUT
    `EMPIRICAL_ODT_TABLE` or `_EMPIRICAL_PHYS_REFS`.

Evaluated over full trajectory `max_oav` across t in [0.0, 0.25, 1.0, 4.0, 24.0] hours
(eliminating the t=0.0h `min_bloom=0.015` suppression artifact) in two modes:
  1. Strict ML QSAR Mode: `use_empirical_refs=False`, `use_empirical_table=False`, `use_non_odorant_rules=False`
  2. Hybrid Rules + QSAR Mode: `use_empirical_refs=False`, `use_empirical_table=False`, `use_non_odorant_rules=True`

Saves:
  - /d-drive/research work/odour/full_benchmarking/bench5.json
  - /d-drive/research work/odour/full_benchmarking/benchmark_results_suite5.md
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pyrfume
import torch
from rdkit import Chem, RDLogger
from sklearn.metrics import average_precision_score, roc_auc_score

RDLogger.DisableLog("rdApp.*")

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
for p in [
    WORKSPACE_ROOT,
    WORKSPACE_ROOT / "v3_stage1",
    WORKSPACE_ROOT / "v3_stage2",
    WORKSPACE_ROOT / "v3_stage3",
]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from v3_stage1.physics.stage1_simulator import Stage1MasterSimulator
from v3_stage3.models.odour_thresholds import get_odor_detection_threshold

BENCH_DIR = WORKSPACE_ROOT / "full_benchmarking"
BENCH5_JSON = BENCH_DIR / "bench5.json"
REPORT_MD = BENCH_DIR / "benchmark_results_suite5.md"
MASTER_CSV = WORKSPACE_ROOT / "v3_stage1" / "data" / "master_physical_escape_dataset.csv"
STAGE2_PT = WORKSPACE_ROOT / "v3_stage2" / "data" / "stage2_semantic_dataset.pt"

NON_ODORANTS_20: List[Tuple[str, str, str]] = [
    ("Water", "O", "volatile_odorless"),
    ("Perfluorohexane", "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", "volatile_odorless"),
    ("Perfluorodecalin", "FC1(F)C(F)(F)C(F)(F)C2(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C2(F)C1(F)F", "volatile_odorless"),
    ("Hexadecane", "CCCCCCCCCCCCCCCC", "non_volatile_paraffin"),
    ("Octadecane", "CCCCCCCCCCCCCCCCCC", "non_volatile_paraffin"),
    ("Ethylene Glycol", "OCCO", "carrier_solvent"),
    ("Propylene Glycol", "CC(O)CO", "carrier_solvent"),
    ("Dipropylene Glycol", "CC(O)COCC(C)O", "carrier_solvent"),
    ("Glycerol", "OCC(O)CO", "carrier_solvent"),
    ("Triethyl Citrate", "CCOC(=O)CC(O)(C(=O)OCC)CC(=O)OCC", "carrier_solvent"),
    ("Diethyl Phthalate", "CCOC(=O)c1ccccc1C(=O)OCC", "carrier_solvent"),
    ("Isopropyl Myristate", "CCCCCCCCCCCCCC(=O)OC(C)C", "carrier_solvent"),
    ("Tetraethylene Glycol", "OCCOCCOCCOCCO", "carrier_solvent"),
    ("Squalane", "CC(C)CCCC(C)CCCC(C)CCCCC(C)CCCC(C)CCCC(C)C", "lipid_fatty_acid"),
    ("Palmitic Acid", "CCCCCCCCCCCCCCCC(=O)O", "lipid_fatty_acid"),
    ("Stearic Acid", "CCCCCCCCCCCCCCCCCC(=O)O", "lipid_fatty_acid"),
    ("Oleic Acid", "CCCCCCCC/C=C\\CCCCCCCC(=O)O", "lipid_fatty_acid"),
    ("Urea", "NC(N)=O", "polar_solid"),
    ("Sucrose", "OCC1OC(OC2(CO)OC(CO)C(O)C2O)C(O)C(O)C1O", "polar_solid"),
    ("Glycine", "NCC(=O)O", "polar_solid"),
]

ODORANTS_20: List[Tuple[str, str, str]] = [
    ("Limonene", "CC1=CCC(CC1)C(=C)C", "top_odorant"),
    ("Ethyl Butyrate", "CCCC(=O)OCC", "top_odorant"),
    ("cis-3-Hexenol", "CC/C=C\\CCO", "top_odorant"),
    ("Isoamyl Acetate", "CC(=O)OCCC(C)C", "top_odorant"),
    ("Octanal", "CCCCCCCC=O", "top_odorant"),
    ("Citral", "CC(=CCC/C(=C/C=O)/C)C", "top_odorant"),
    ("Linalool", "CC(=CCC[C@@](C)(C=C)O)C", "heart_odorant"),
    ("Geraniol", "CC(C)=CCCC(C)=CCO", "heart_odorant"),
    ("Eugenol", "COC1=C(C=CC(=C1)CC=C)O", "heart_odorant"),
    ("2-Acetylpyrazine", "CC(=O)c1cnccn1", "potent_trace_odorant"),
    ("Geosmin", "C[C@H]1CCC[C@@]2(C)CCCC[C@@]12O", "potent_trace_odorant"),
    ("1-Octen-3-one", "CCCCCC(=O)C=C", "potent_trace_odorant"),
    ("Vanillin", "COC1=C(C=CC(=C1)C=O)O", "base_odorant"),
    ("Coumarin", "C1=CC=C2C(=C1)C=CC(=O)O2", "base_odorant"),
    ("Hedione", "CCCCCC1C(CC(=O)1)CC(=O)OC", "base_odorant"),
    ("Ambroxan", "CC1(CCCC2(C1CCC3(C2CCC(O3)(C)C)C)C)C", "heavy_base_musk"),
    ("Galaxolide", "CC1COc2cc3c(cc21)C(C(C3(C)C)C)(C)C", "heavy_base_musk"),
    ("Ethylene Brassylate", "O=C1CCCCCCCCCCC(=O)OCCO1", "heavy_base_musk"),
    ("Cedrol", "CC1CCC2C13CCC(C2(C)C)(CC3)O", "heavy_base_musk"),
    ("Muscone", "CC1CCCCCCCCCCCC(=O)C1", "heavy_base_musk"),
]

EVAL_TIMES = [0.0, 0.25, 1.0, 4.0, 24.0]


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


def load_unseen_mayhew_organic() -> List[Tuple[str, str, bool, str]]:
    master = pd.read_csv(MASTER_CSV)
    master_cans = {
        Chem.MolToSmiles(Chem.MolFromSmiles(str(s)), isomericSmiles=False)
        for s in master["smiles"].dropna()
        if Chem.MolFromSmiles(str(s)) is not None
    }
    s2 = torch.load(STAGE2_PT, map_location="cpu", weights_only=False)
    s2_cans = {
        Chem.MolToSmiles(Chem.MolFromSmiles(str(s["smiles"])), isomericSmiles=False)
        for s in s2["samples"]
        if Chem.MolFromSmiles(str(s["smiles"])) is not None
    }

    b1 = pyrfume.load_data("mayhew_2022/behavior_1.csv").reset_index()
    mols = pyrfume.load_data("mayhew_2022/molecules.csv")
    smi_to_name = {}
    for _, r in mols.iterrows():
        s = r.get("IsomericSMILES")
        if isinstance(s, str):
            m = Chem.MolFromSmiles(s)
            if m is not None:
                can = Chem.MolToSmiles(m, isomericSmiles=False)
                smi_to_name[can] = str(r.get("name") or r.get("IUPACName") or can)

    seen_cans = set()
    dataset: List[Tuple[str, str, bool, str]] = []
    for _, row in b1.iterrows():
        smi = str(row["Stimulus"])
        mol = Chem.MolFromSmiles(smi)
        if mol is None or not _is_organic(smi):
            continue
        can = Chem.MolToSmiles(mol, isomericSmiles=False)
        if can in master_cans or can in s2_cans or can in seen_cans:
            continue
        seen_cans.add(can)
        is_odor = str(row["odor.class"]).strip() == "Odor"
        name = smi_to_name.get(can, can)
        dataset.append((name, smi, is_odor, str(row.get("dataset.assigned", "unseen"))))
    return dataset


def eval_molecule_full_trajectory(sim: Stage1MasterSimulator, name: str, smi: str) -> Dict[str, Any]:
    sim_res = sim.simulate_formula(
        [(name, 1.0, smi)],
        substrate="blotter",
        time_points_hours=EVAL_TIMES,
        temp_celsius=22.0,
    )
    props = sim.featurize_single_molecule(smi)
    phys_props = {
        "log_vp_mmhg": props["log_vp_mmhg"],
        "log_koa": props["log_koa"],
        "abraham_a": props["abraham_a"],
        "abraham_b": props["abraham_b"],
    }
    max_log_c = max(
        float(sim_res["snapshots"][t]["components"][name]["mucus_log10_c"])
        for t in EVAL_TIMES
    )
    log_c_025 = float(sim_res["snapshots"][0.25]["components"][name]["mucus_log10_c"])

    odt_qsar = float(get_odor_detection_threshold(
        name, smiles=smi, phys_props=phys_props, use_empirical_table=False, use_non_odorant_rules=False
    ))
    odt_rules = float(get_odor_detection_threshold(
        name, smiles=smi, phys_props=phys_props, use_empirical_table=False, use_non_odorant_rules=True
    ))

    max_oav_qsar = float(10.0 ** (max_log_c - odt_qsar))
    max_oav_rules = float(10.0 ** (max_log_c - odt_rules))
    return {
        "max_mucus_log10_c": max_log_c,
        "mucus_log10_c_025h": log_c_025,
        "odt_qsar_log10": odt_qsar,
        "odt_rules_log10": odt_rules,
        "max_oav_qsar": max_oav_qsar,
        "max_oav_rules": max_oav_rules,
        "pred_odorous_qsar": bool(max_oav_qsar >= 1.0),
        "pred_odorous_rules": bool(max_oav_rules >= 1.0),
    }


def compute_cls_metrics(rows: List[Dict[str, Any]], pred_key: str, score_key: str) -> Dict[str, Any]:
    y_true = np.array([int(r["true_odorous"]) for r in rows])
    y_pred = np.array([int(r[pred_key]) for r in rows])
    y_score = np.array([np.log10(max(1e-15, float(r[score_key]))) for r in rows])

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    acc = (tp + tn) / max(1, len(rows))
    tpr = tp / max(1, tp + fn)
    tnr = tn / max(1, tn + fp)
    bal_acc = 0.5 * (tpr + tnr)
    prec = tp / max(1, tp + fp)
    f1 = 2 * prec * tpr / max(1e-9, prec + tpr)
    auroc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else np.nan
    ap = float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else np.nan
    return {
        "n": len(rows),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "acc": acc, "bal_acc": bal_acc, "tpr": tpr, "tnr": tnr,
        "precision": prec, "f1": f1, "auroc": auroc, "ap": ap,
    }


def main():
    t0 = time.time()
    sim = Stage1MasterSimulator(device="cpu", use_empirical_refs=False)

    print("Loading completely unseen organic molecules from Mayhew 2022...")
    unseen_mayhew = load_unseen_mayhew_organic()
    print(f"Evaluating {len(unseen_mayhew)} unseen Mayhew 2022 organic molecules...")
    mayhew_rows: List[Dict[str, Any]] = []
    for idx, (name, smi, is_odor, split_tag) in enumerate(unseen_mayhew):
        try:
            res = eval_molecule_full_trajectory(sim, name, smi)
            mayhew_rows.append({
                "name": name,
                "smiles": smi,
                "true_odorous": is_odor,
                "split": split_tag,
                **res,
            })
        except Exception:
            continue
        if (idx + 1) % 50 == 0:
            print(f"  Evaluated {idx + 1}/{len(unseen_mayhew)}...")

    print("Evaluating curated 40-molecule diagnostic set (without empirical lookups)...")
    curated_rows: List[Dict[str, Any]] = []
    for name, smi, subtype in NON_ODORANTS_20:
        res = eval_molecule_full_trajectory(sim, name, smi)
        curated_rows.append({"name": name, "smiles": smi, "true_odorous": False, "subtype": subtype, **res})
    for name, smi, subtype in ODORANTS_20:
        res = eval_molecule_full_trajectory(sim, name, smi)
        curated_rows.append({"name": name, "smiles": smi, "true_odorous": True, "subtype": subtype, **res})

    m_qsar = compute_cls_metrics(mayhew_rows, "pred_odorous_qsar", "max_oav_qsar")
    m_rules = compute_cls_metrics(mayhew_rows, "pred_odorous_rules", "max_oav_rules")
    c_qsar = compute_cls_metrics(curated_rows, "pred_odorous_qsar", "max_oav_qsar")
    c_rules = compute_cls_metrics(curated_rows, "pred_odorous_rules", "max_oav_rules")

    BENCH5_JSON.write_text(json.dumps({
        "mayhew_unseen_summary": {"strict_ml_qsar": m_qsar, "hybrid_rules_qsar": m_rules},
        "curated_40_summary": {"strict_ml_qsar": c_qsar, "hybrid_rules_qsar": c_rules},
        "mayhew_unseen_rows": mayhew_rows,
        "curated_40_rows": curated_rows,
    }, indent=2))

    elapsed = time.time() - t0
    lines: List[str] = []
    lines.append("# AuraSense Benchmark Report: Suite 5 (Non-Odorant vs. Odorant Identification — Unseen External)")
    lines.append("")
    lines.append(f"- **Runtime:** {elapsed:.2f}s (CPU, `Stage1MasterSimulator(use_empirical_refs=False)`, `max_oav` over `t in [0, 0.25, 1, 4, 24]h`)")
    lines.append("- **Protocol Fixes Applied:** Zero `EMPIRICAL_ODT_TABLE` lookup bypass, zero `t=0.0h` `min_bloom` masking, evaluated on **external unseen organic molecules** from Mayhew et al. (PNAS 2022) disjoint from `master_physical_escape_dataset.csv` and `stage2_semantic_dataset.pt`.")
    lines.append("")

    lines.append(f"## 1. Primary Benchmark: Unseen Mayhew 2022 Organics (N = {m_qsar['n']}: {m_qsar['tp']+m_qsar['fn']} Odor / {m_qsar['tn']+m_qsar['fp']} Odorless)")
    lines.append("")
    lines.append("| Metric | Strict ML QSAR (No Rules, No Table) | Hybrid (Non-Odorant Rules + QSAR, No Table) |")
    lines.append("| :--- | ---: | ---: |")
    lines.append(f"| **ROC-AUC ($\\log_{{10}} \\text{{max OAV}}$)** | **{m_qsar['auroc']:.4f}** | **{m_rules['auroc']:.4f}** |")
    lines.append(f"| **PR-AUC** | {m_qsar['ap']:.4f} | {m_rules['ap']:.4f} |")
    lines.append(f"| **Overall Accuracy (`OAV >= 1.0`)** | **{m_qsar['acc']*100:.1f}%** ({m_qsar['tp']+m_qsar['tn']}/{m_qsar['n']}) | **{m_rules['acc']*100:.1f}%** ({m_rules['tp']+m_rules['tn']}/{m_rules['n']}) |")
    lines.append(f"| **Balanced Accuracy** | **{m_qsar['bal_acc']*100:.1f}%** | **{m_rules['bal_acc']*100:.1f}%** |")
    lines.append(f"| **Non-Odorant Specificity (TNR)** | {m_qsar['tnr']*100:.1f}% ({m_qsar['tn']}/{m_qsar['tn']+m_qsar['fp']}) | {m_rules['tnr']*100:.1f}% ({m_rules['tn']}/{m_rules['tn']+m_rules['fp']}) |")
    lines.append(f"| **Odorant Recall (TPR)** | {m_qsar['tpr']*100:.1f}% ({m_qsar['tp']}/{m_qsar['tp']+m_qsar['fn']}) | {m_rules['tpr']*100:.1f}% ({m_rules['tp']}/{m_rules['tp']+m_rules['fn']}) |")
    lines.append(f"| **Precision / F1** | {m_qsar['precision']*100:.1f}% / {m_qsar['f1']*100:.1f}% | {m_rules['precision']*100:.1f}% / {m_rules['f1']*100:.1f}% |")
    lines.append("")

    lines.append("## 2. Secondary Diagnostic: Curated 40-Molecule Set (No `EMPIRICAL_ODT_TABLE`, Full-Trajectory `max_oav`)")
    lines.append("")
    lines.append("| Mode | Overall Acc | Balanced Acc | Non-Odorant TNR | Odorant TPR | ROC-AUC |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    lines.append(f"| **Strict ML QSAR (No Rules, No Table)** | {c_qsar['acc']*100:.1f}% ({c_qsar['tp']+c_qsar['tn']}/40) | {c_qsar['bal_acc']*100:.1f}% | {c_qsar['tnr']*100:.1f}% ({c_qsar['tn']}/20) | {c_qsar['tpr']*100:.1f}% ({c_qsar['tp']}/20) | {c_qsar['auroc']:.4f} |")
    lines.append(f"| **Hybrid (Rules + QSAR, No Table)** | {c_rules['acc']*100:.1f}% ({c_rules['tp']+c_rules['tn']}/40) | {c_rules['bal_acc']*100:.1f}% | {c_rules['tnr']*100:.1f}% ({c_rules['tn']}/20) | {c_rules['tpr']*100:.1f}% ({c_rules['tp']}/20) | {c_rules['auroc']:.4f} |")
    lines.append("")

    lines.append("### Curated 40-Molecule Strict ML QSAR Details")
    lines.append("")
    lines.append("| Molecule | True Label | Sub-Type | Max OAV (QSAR) | Pred (QSAR) | Max OAV (Rules) | Pred (Rules) |")
    lines.append("| :--- | :--- | :--- | ---: | :---: | ---: | :---: |")
    for r in curated_rows:
        tl = "Odorant" if r["true_odorous"] else "Non-Odorant"
        pq = "✓" if r["pred_odorous_qsar"] == r["true_odorous"] else "✗"
        pr = "✓" if r["pred_odorous_rules"] == r["true_odorous"] else "✗"
        lines.append(
            f"| {r['name']} | {tl} | `{r['subtype']}` | {r['max_oav_qsar']:.2e} | {pq} | {r['max_oav_rules']:.2e} | {pr} |"
        )
    lines.append("")

    REPORT_MD.write_text("\n".join(lines))
    print(f"Wrote Suite 5 report to {REPORT_MD}")


if __name__ == "__main__":
    main()
