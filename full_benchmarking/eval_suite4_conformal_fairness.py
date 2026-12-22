#!/usr/bin/env python3
"""
Suite 4 Benchmark: Conformal Validity & Multi-Human Fairness (Leakage-Free)
===========================================================================
Evaluates AuraSense Stage 3 across all 55 real human observers from the
DREAM / Keller et al. (Science 2017) dataset via pyrfume:
  - Test 4A: Global Shared Model Fairness (all 55 subjects) evaluated on BOTH:
             1) 17-Tag Calibrated `western_perfumer` (sharp model: coverage, |C(X)|,
                exact hypergeometric random-set baseline, and excess coverage)
             2) 6-Tag `dream_consensus_panel` (with v4 alias pruning fix, coverage,
                |C(X)|, random-set baseline, and excess coverage)
  - Test 4B: Molecule-Grouped Personalized Split-Conformal Calibration (50/50 split
             by unique SMILES per subject — zero molecule overlap between cal & test),
             reporting both coverage AND sharpness |C(X)| / 6 + excess coverage.
  - Test 4C: Consensus vs. Minority-Perceiver Bias + Leakage-Free Specific Anosmia Check
             (ZERO test-label oracle leakage; evaluates shared model FP rate plus
             50/50 molecule-split out-of-sample `w_user` receptor modulation).

Saves:
  - /d-drive/research work/odour/full_benchmarking/bench4_fairness_summary.json
  - /d-drive/research work/odour/full_benchmarking/benchmark_results_suite4.md
"""

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pyrfume
import torch
from scipy.stats import spearmanr

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
for p in [
    WORKSPACE_ROOT,
    WORKSPACE_ROOT / "v3_stage1",
    WORKSPACE_ROOT / "v3_stage2",
    WORKSPACE_ROOT / "v3_stage3",
    WORKSPACE_ROOT / "full_benchmarking",
]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from v3_stage3.models.user_semantic_engine import UserProfile, UserSemanticEngine
from benchmarks.calibrate_expanded_vocabulary import PERFUMER_CATEGORIES, REPRESENTATIVE_SMILES

BENCH_DIR = WORKSPACE_ROOT / "full_benchmarking"
OUT_JSON = BENCH_DIR / "bench4_fairness_summary.json"
REPORT_MD = BENCH_DIR / "benchmark_results_suite4.md"

DREAM_TO_CONSENSUS_TAG = {
    "FLOWER": "Floral (Flower)",
    "FRUIT": "Fruity (Fruit)",
    "SWEET": "Sweet (Bakery/Gourmand)",
    "WOOD": "Woody (Wood)",
    "SPICES": "Spicy (Spices)",
    "MUSKY": "Musky (Musk/Fixative)",
}
DREAM_TO_PERFUMER_BROAD = {
    "FLOWER": ["Floral Heart Note", "Rose / Rosy Note"],
    "FRUIT": ["Fruity Fresh Note", "Citrus Top Note"],
    "SWEET": ["Gourmand / Sweet Note", "Tonka / Coumarin Note", "Balsamic / Amber Note"],
    "WOOD": ["Woody Base Note", "Earthy / Patchouli Note"],
    "SPICES": ["Spicy Warm Note"],
    "MUSKY": ["Musky / Animalic Note"],
}
TARGET_DESCRIPTORS = list(DREAM_TO_CONSENSUS_TAG.keys())


def init_western_perfumer_local(engine: UserSemanticEngine) -> Any:
    user = engine.get_or_create_user("western_perfumer", name="Western Analytical Perfumer")
    if len(user.custom_tags) == 0:
        for cat, smis in REPRESENTATIVE_SMILES.items():
            desc = PERFUMER_CATEGORIES[cat]["description"]
            reps = PERFUMER_CATEGORIES[cat]["representative"]
            ox = 0.45 if "Oxid" in cat else 0.0
            engine.register_user_tag(
                user_id="western_perfumer",
                tag_name=cat,
                exemplars=[(s, -3.5, ox) for s in smis],
                exemplar_names=reps,
                blend_tolerance=0.20,
                description=desc,
            )
    return user


def safe_cid(val) -> int:
    try:
        s = str(val).strip()
        if s == "109-19-0":
            return 8038
        if s == "3796-70-1":
            return 1549778
        return int(float(s))
    except Exception:
        return 0


def hypergeom_random_hit_prob(set_size: int, n_targets: int, vocab_size: int) -> float:
    """Exact probability that a uniformly random subset of size `set_size` out of `vocab_size` hits >=1 of `n_targets`."""
    if set_size <= 0 or n_targets <= 0:
        return 0.0
    if set_size > vocab_size - n_targets:
        return 1.0
    return 1.0 - (math.comb(vocab_size - n_targets, set_size) / math.comb(vocab_size, set_size))


def tag_matches_dream(active_tags: List[str], dream_desc: str) -> bool:
    target = DREAM_TO_CONSENSUS_TAG[dream_desc].lower()
    return any(t.lower() == target for t in active_tags)


def perfumer_matches_dream(active_tags: List[str], dream_desc: str) -> bool:
    targets = {t.lower() for t in DREAM_TO_PERFUMER_BROAD[dream_desc]}
    return any(t.lower() in targets for t in active_tags)


def age_bucket(age: float) -> str:
    if not np.isfinite(age) or age <= 0:
        return "Unknown"
    if age <= 30:
        return "<=30"
    if age <= 45:
        return "31-45"
    return ">45"


def fit_w_user_from_cal(
    cal_df: pd.DataFrame,
    cohort_mean_int: Dict[str, float],
    mol_cache: Dict[str, Dict[str, Any]],
) -> torch.Tensor:
    """Fits w_user in [0.25, 2.50]^64 strictly from held-in calibration intensity ratings."""
    Z_rows: List[np.ndarray] = []
    r_diffs: List[float] = []
    mol_means = cal_df.groupby("SMILES")["Value"].mean()
    for smi, subj_val in mol_means.items():
        if smi not in mol_cache:
            continue
        c_val = float(cohort_mean_int.get(smi, 0.0))
        if c_val < 5.0:
            continue
        ratio = (float(subj_val) + 10.0) / (c_val + 10.0)
        Z_rows.append(mol_cache[smi]["z_64"].numpy())
        r_diffs.append(ratio - 1.0)
    if len(Z_rows) < 15:
        return torch.ones(64, dtype=torch.float32)
    Z_mat = np.stack(Z_rows, axis=0)
    y_vec = np.array(r_diffs, dtype=np.float32)
    A = Z_mat.T @ Z_mat + 15.0 * np.eye(64, dtype=np.float32)
    b = Z_mat.T @ y_vec
    delta_w = np.linalg.solve(A, b)
    return torch.clamp(torch.from_numpy(1.0 + delta_w).float(), 0.25, 2.50)


def main():
    t0 = time.time()
    print("Loading Keller 2016 (DREAM) human psychophysics data...")
    beh = pyrfume.load_data("keller_2016/behavior.csv")
    stim = pyrfume.load_data("keller_2016/stimuli.csv")
    mols = pyrfume.load_data("keller_2016/molecules.csv")
    subs = pyrfume.load_data("keller_2016/subjects.csv")

    stim_to_cid = {safe_cid(k): safe_cid(v) for k, v in zip(stim["Stimulus"], stim["CIDs"])}
    cid_to_smi = {safe_cid(k): str(v) for k, v in zip(mols["CID"], mols["CanonicalSMILES"]) if pd.notna(v)}

    sub_meta: Dict[int, Dict[str, Any]] = {}
    for _, row in subs.iterrows():
        sid = int(row["Subjects"])
        age_val = float(row["Age"]) if pd.notna(row.get("Age")) else 0.0
        sub_meta[sid] = {
            "subject_id": sid,
            "gender": str(row.get("Gender", "Unknown")).strip(),
            "age": age_val,
            "age_bucket": age_bucket(age_val),
            "race": str(row.get("Race", "Unknown")).strip(),
            "ethnicity": str(row.get("Ethnicity", "Unknown")).strip(),
        }

    beh_desc = beh[beh["MeasurementValue"].isin(TARGET_DESCRIPTORS)].copy()
    beh_desc["Value"] = pd.to_numeric(beh_desc["Value"], errors="coerce").fillna(0.0)
    beh_desc["CID"] = beh_desc["Stimulus"].map(lambda s: stim_to_cid.get(safe_cid(s), 0))
    beh_desc["SMILES"] = beh_desc["CID"].map(lambda c: cid_to_smi.get(c, ""))
    beh_desc = beh_desc[beh_desc["SMILES"] != ""].copy()

    beh_int = beh[beh["MeasurementValue"] == "HOW STRONG IS THE SMELL?"].copy()
    beh_int["Value"] = pd.to_numeric(beh_int["Value"], errors="coerce").fillna(0.0)
    beh_int["CID"] = beh_int["Stimulus"].map(lambda s: stim_to_cid.get(safe_cid(s), 0))
    beh_int["SMILES"] = beh_int["CID"].map(lambda c: cid_to_smi.get(c, ""))
    beh_int = beh_int[beh_int["SMILES"] != ""].copy()
    cohort_mean_int = beh_int.groupby("SMILES")["Value"].mean().to_dict()

    cohort_desc_mean = beh_desc.groupby(["SMILES", "MeasurementValue"])["Value"].mean().to_dict()

    unique_smiles = sorted(beh_desc["SMILES"].unique())
    print(f"Encoding {len(unique_smiles)} unique Keller 2016 molecules through UserSemanticEngine...")
    engine = UserSemanticEngine(device="cpu")
    engine.load_real_observers()
    shared_user = engine.get_or_create_user("dream_consensus_panel")
    perfumer_user = init_western_perfumer_local(engine)

    mol_cache: Dict[str, Dict[str, Any]] = {}
    for idx, smi in enumerate(unique_smiles):
        try:
            z_64 = engine.encode_single_molecule(smi, log10_c_mucus=-4.0, m_ox=0.0)
            v4_sem = {"mol": engine._predict_v4_molecule_semantics(smi, z_64)}
            occ_w = {"mol": 1.0}
            phys_s = {"mol": {"smiles": smi, "mucus_log10_c": -4.0}}
            preds = shared_user.predict_tags(
                z_64, alpha=0.10, physical_states=phys_s, autoxidation_pct=0.0, v4_comp_sem=v4_sem, occupancy_weights=occ_w
            )
            p_preds = perfumer_user.predict_tags(
                z_64, alpha=0.10, physical_states=phys_s, autoxidation_pct=0.0, v4_comp_sem=v4_sem, occupancy_weights=occ_w
            )
            active_names = [t["tag_name"] for t in preds["active_tags"]]
            perf_active_names = [t["tag_name"] for t in p_preds["active_tags"]]

            desc_scores = {}
            eval_map = {t["tag_name"].lower(): t for t in preds["all_evaluated_tags"]}
            for d_name, c_tag in DREAM_TO_CONSENSUS_TAG.items():
                t_info = eval_map.get(c_tag.lower(), {})
                desc_scores[d_name] = float(t_info.get("similarity", t_info.get("score", 0.0)))

            mol_cache[smi] = {
                "z_64": z_64,
                "v4_sem": v4_sem,
                "occ_w": occ_w,
                "phys_s": phys_s,
                "active_tags": active_names,
                "set_size": len(active_names),
                "perf_active_tags": perf_active_names,
                "perf_set_size": len(perf_active_names),
                "desc_scores": desc_scores,
            }
        except Exception:
            continue
        if (idx + 1) % 100 == 0:
            print(f"  Encoded {idx + 1}/{len(unique_smiles)} molecules...")

    subject_rows: List[Dict[str, Any]] = []
    all_subjects = sorted(beh_desc["Subject"].unique())

    for sid in all_subjects:
        s_df = beh_desc[beh_desc["Subject"] == sid]
        pos_df = s_df[s_df["Value"] >= 30.0]
        if len(pos_df) < 5:
            continue

        hits_dream = 0
        hits_perf = 0
        rand_dream_probs: List[float] = []
        rand_perf_probs: List[float] = []
        set_sizes_dream: List[int] = []
        set_sizes_perf: List[int] = []

        for _, row in pos_df.iterrows():
            smi = row["SMILES"]
            desc = row["MeasurementValue"]
            if smi not in mol_cache:
                continue
            mc = mol_cache[smi]
            hits_dream += int(tag_matches_dream(mc["active_tags"], desc))
            hits_perf += int(perfumer_matches_dream(mc["perf_active_tags"], desc))
            set_sizes_dream.append(mc["set_size"])
            set_sizes_perf.append(mc["perf_set_size"])
            rand_dream_probs.append(hypergeom_random_hit_prob(mc["set_size"], 1, 6))
            rand_perf_probs.append(hypergeom_random_hit_prob(mc["perf_set_size"], len(DREAM_TO_PERFUMER_BROAD[desc]), 17))

        subj_vals, cohort_vals = [], []
        for _, row in s_df.iterrows():
            smi, desc = row["SMILES"], row["MeasurementValue"]
            if (smi, desc) in cohort_desc_mean:
                subj_vals.append(float(row["Value"]))
                cohort_vals.append(float(cohort_desc_mean[(smi, desc)]))

        typicality_rho = float(spearmanr(subj_vals, cohort_vals).statistic) if len(subj_vals) >= 20 else np.nan

        # Test 4C: Leakage-Free Specific Anosmia Check (50/50 Molecule-Grouped Split; ZERO oracle test labels)
        s_int = beh_int[(beh_int["Subject"] == sid) & (beh_int["SMILES"].isin(mol_cache))].copy()
        sub_int_mols = sorted(s_int["SMILES"].unique())
        rng_int = np.random.default_rng(seed=1000 + int(sid))
        perm_int = rng_int.permutation(len(sub_int_mols))
        half_int = len(sub_int_mols) // 2
        cal_int_mols = {sub_int_mols[i] for i in perm_int[:half_int]}
        test_int_mols = {sub_int_mols[i] for i in perm_int[half_int:]}

        cal_int_df = s_int[s_int["SMILES"].isin(cal_int_mols)]
        test_int_df = s_int[s_int["SMILES"].isin(test_int_mols)]
        w_user_fit = fit_w_user_from_cal(cal_int_df, cohort_mean_int, mol_cache)

        # Evaluate on held-out test molecules where subject has specific anosmia (Value == 0 & cohort >= 65)
        anosmia_test = test_int_df[
            (test_int_df["Value"] == 0.0)
            & (test_int_df["SMILES"].map(lambda x: cohort_mean_int.get(x, 0.0)) >= 65.0)
        ]
        anosmia_n = 0
        anosmia_shared_fp_dream = 0
        anosmia_shared_fp_perf = 0
        anosmia_wuser_fp_perf = 0

        # Build a clean temporary UserProfile with ONLY the calibration-fitted w_user (no test SMILES in specific_anosmias!)
        pers_eval_user = UserProfile(user_id=f"pers_eval_{sid}", manifold_dim=64, receptor_sensitivity=w_user_fit)
        pers_eval_user.perceptual_transform = engine.perceptual_readout
        pers_eval_user.custom_tags = perfumer_user.custom_tags

        for _, arow in anosmia_test.iterrows():
            smi = arow["SMILES"]
            if smi not in mol_cache:
                continue
            anosmia_n += 1
            mc = mol_cache[smi]
            if mc["set_size"] > 0:
                anosmia_shared_fp_dream += 1
            if mc["perf_set_size"] > 0:
                anosmia_shared_fp_perf += 1
            obs_p = pers_eval_user.predict_tags(
                mc["z_64"],
                alpha=0.10,
                physical_states=mc["phys_s"],
                autoxidation_pct=0.0,
                v4_comp_sem=mc["v4_sem"],
                occupancy_weights=mc["occ_w"],
            )
            if len(obs_p["active_tags"]) > 0:
                anosmia_wuser_fp_perf += 1

        # Test 4B: Molecule-Grouped Personalized Split-Conformal Calibration (50/50 split by unique SMILES)
        pos_valid = pos_df[pos_df["SMILES"].isin(mol_cache)]
        pos_unique_mols = sorted(pos_valid["SMILES"].unique())
        pers_cov = np.nan
        pers_set_size = np.nan
        pers_rand_base = np.nan
        if len(pos_unique_mols) >= 10:
            rng_p = np.random.default_rng(seed=42 + int(sid))
            perm_m = rng_p.permutation(len(pos_unique_mols))
            n_cal_m = max(4, int(0.5 * len(pos_unique_mols)))
            cal_mols = {pos_unique_mols[i] for i in perm_m[:n_cal_m]}
            test_mols = {pos_unique_mols[i] for i in perm_m[n_cal_m:]}

            cal_rows_p = pos_valid[pos_valid["SMILES"].isin(cal_mols)]
            test_rows_p = pos_valid[pos_valid["SMILES"].isin(test_mols)]
            if len(cal_rows_p) >= 5 and len(test_rows_p) >= 5:
                cal_nonconf = [
                    1.0 - mol_cache[r["SMILES"]]["desc_scores"][r["MeasurementValue"]]
                    for _, r in cal_rows_p.iterrows()
                ]
                q_level = min(1.0, np.ceil((len(cal_nonconf) + 1) * 0.90) / len(cal_nonconf))
                q_hat = float(np.quantile(cal_nonconf, q_level, method="higher"))

                hits_p = []
                sizes_p = []
                for _, r in test_rows_p.iterrows():
                    sc_map = mol_cache[r["SMILES"]]["desc_scores"]
                    active_p = [d for d, sc in sc_map.items() if (1.0 - sc) <= q_hat]
                    hits_p.append(int(r["MeasurementValue"] in active_p))
                    sizes_p.append(len(active_p))
                pers_cov = float(np.mean(hits_p))
                pers_set_size = float(np.mean(sizes_p))
                pers_rand_base = pers_set_size / 6.0

        meta = sub_meta.get(int(sid), {"gender": "Unknown", "age_bucket": "Unknown", "race": "Unknown"})
        n_pos = len(set_sizes_dream)
        cov_dream = hits_dream / max(1, n_pos)
        cov_perf = hits_perf / max(1, n_pos)
        rand_dream = float(np.mean(rand_dream_probs)) if rand_dream_probs else 0.0
        rand_perf = float(np.mean(rand_perf_probs)) if rand_perf_probs else 0.0

        subject_rows.append({
            "subject_id": int(sid),
            "gender": meta["gender"],
            "age_bucket": meta["age_bucket"],
            "race": meta["race"],
            "n_pos_eval": n_pos,
            "shared_coverage": cov_dream,
            "mean_set_size": float(np.mean(set_sizes_dream)) if set_sizes_dream else 0.0,
            "rand_base_dream": rand_dream,
            "excess_cov_dream": cov_dream - rand_dream,
            "perf_coverage": cov_perf,
            "perf_set_size": float(np.mean(set_sizes_perf)) if set_sizes_perf else 0.0,
            "rand_base_perf": rand_perf,
            "excess_cov_perf": cov_perf - rand_perf,
            "typicality_rho": typicality_rho,
            "anosmia_n": anosmia_n,
            "anosmia_shared_fp_dream": anosmia_shared_fp_dream,
            "anosmia_shared_fp_perf": anosmia_shared_fp_perf,
            "anosmia_wuser_fp_perf": anosmia_wuser_fp_perf,
            "pers_coverage": pers_cov,
            "pers_set_size": pers_set_size,
            "pers_excess_cov": (pers_cov - pers_rand_base) if np.isfinite(pers_cov) else np.nan,
        })

    df_sub = pd.DataFrame(subject_rows)

    def summarize_model(cov_col: str, size_col: str, rand_col: str, exc_col: str) -> Dict[str, Any]:
        c = df_sub[cov_col].values
        return {
            "mean_coverage": float(np.mean(c)),
            "std_coverage": float(np.std(c)),
            "min_coverage_worst_subject": float(np.min(c)),
            "p5_coverage": float(np.percentile(c, 5)),
            "max_coverage": float(np.max(c)),
            "max_min_disparity_gap": float(np.max(c) - np.min(c)),
            "pct_subjects_meeting_90_target": float(np.mean(c >= 0.90)),
            "mean_set_size": float(df_sub[size_col].mean()),
            "random_set_baseline": float(df_sub[rand_col].mean()),
            "mean_excess_coverage": float(df_sub[exc_col].mean()),
        }

    sum_perf = summarize_model("perf_coverage", "perf_set_size", "rand_base_perf", "excess_cov_perf")
    sum_dream = summarize_model("shared_coverage", "mean_set_size", "rand_base_dream", "excess_cov_dream")

    pers_valid = df_sub.dropna(subset=["pers_coverage"])
    typ_df = df_sub.dropna(subset=["typicality_rho"])
    typ_corr_perf = float(spearmanr(typ_df["typicality_rho"], typ_df["perf_coverage"]).statistic)
    typ_corr_dream = float(spearmanr(typ_df["typicality_rho"], typ_df["shared_coverage"]).statistic)

    tot_an_n = int(df_sub["anosmia_n"].sum())
    tot_an_dream = int(df_sub["anosmia_shared_fp_dream"].sum())
    tot_an_perf = int(df_sub["anosmia_shared_fp_perf"].sum())
    tot_an_wuser = int(df_sub["anosmia_wuser_fp_perf"].sum())

    def subgroup_table(col: str) -> List[Dict[str, Any]]:
        rows = []
        for gval, gdf in df_sub.groupby(col):
            rows.append({
                "group": str(gval),
                "n_subjects": int(len(gdf)),
                "perf_mean_cov": float(gdf["perf_coverage"].mean()),
                "perf_min_cov": float(gdf["perf_coverage"].min()),
                "perf_set_size": float(gdf["perf_set_size"].mean()),
                "perf_excess": float(gdf["excess_cov_perf"].mean()),
            })
        return sorted(rows, key=lambda x: -x["n_subjects"])

    gender_tbl = subgroup_table("gender")
    age_tbl = subgroup_table("age_bucket")
    race_tbl = subgroup_table("race")

    elapsed = time.time() - t0
    summary = {
        "n_subjects_evaluated": int(len(df_sub)),
        "n_unique_molecules": int(len(mol_cache)),
        "perfumer_17tag_fairness": sum_perf,
        "dream_6tag_fairness": sum_dream,
        "personalized_conformal_molecule_split": {
            "n_subjects": int(len(pers_valid)),
            "mean_coverage": float(pers_valid["pers_coverage"].mean()),
            "p5_coverage": float(np.percentile(pers_valid["pers_coverage"], 5)),
            "min_coverage": float(pers_valid["pers_coverage"].min()),
            "mean_set_size_out_of_6": float(pers_valid["pers_set_size"].mean()),
            "mean_excess_coverage": float(pers_valid["pers_excess_cov"].mean()),
        },
        "consensus_bias_check": {
            "spearman_typicality_vs_perf_coverage": typ_corr_perf,
            "spearman_typicality_vs_dream_coverage": typ_corr_dream,
        },
        "specific_anosmia_leakage_free": {
            "held_out_anosmic_trials": tot_an_n,
            "shared_dream_fp": tot_an_dream,
            "shared_dream_fp_rate": tot_an_dream / max(1, tot_an_n),
            "shared_perfumer_fp": tot_an_perf,
            "shared_perfumer_fp_rate": tot_an_perf / max(1, tot_an_n),
            "cal_fitted_w_user_perfumer_fp": tot_an_wuser,
            "cal_fitted_w_user_perfumer_fp_rate": tot_an_wuser / max(1, tot_an_n),
        },
        "subgroups": {"gender": gender_tbl, "age_bucket": age_tbl, "race": race_tbl},
        "worst_5_subjects_perfumer": df_sub.sort_values("perf_coverage").head(5).to_dict(orient="records"),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, default=str))

    lines: List[str] = []
    lines.append("# AuraSense Benchmark Report: Suite 4 (Conformal Validity & Multi-Human Fairness — Leakage-Free)")
    lines.append("")
    lines.append(f"- **Runtime:** {elapsed:.2f}s (CPU, Keller et al. 2016 / DREAM real human cohort)")
    lines.append(f"- **Subjects Evaluated:** {len(df_sub)} real human observers | **Unique Molecules:** {len(mol_cache)}")
    lines.append("- **Protocol Fixes Applied:** Evaluates coverage AND sharpness $|C(X)|$ on the **same model**, reports exact **Hypergeometric Random-Set Baseline** & **Excess Coverage**, splits personalized conformal & anosmia strictly by **unique SMILES** (zero molecule leakage), and **eliminates the test-label oracle** from Specific Anosmia.")
    lines.append("")

    lines.append("## 1. Global Shared Model Fairness Across All 55 Subjects (Coverage + Sharpness + Random Baseline)")
    lines.append("")
    lines.append("| Fairness Metric | 17-Tag `western_perfumer` (Primary Sharp Model) | 6-Tag `dream_consensus_panel` |")
    lines.append("| :--- | ---: | ---: |")
    lines.append(f"| **Mean Per-Subject Coverage** | **{sum_perf['mean_coverage']*100:.2f}%** | {sum_dream['mean_coverage']*100:.2f}% |")
    lines.append(f"| **Mean Set Size $|C(X)|$** | **{sum_perf['mean_set_size']:.2f} / 17** | {sum_dream['mean_set_size']:.2f} / 6 |")
    lines.append(f"| **Hypergeometric Random-Set Baseline** | {sum_perf['random_set_baseline']*100:.2f}% | {sum_dream['random_set_baseline']*100:.2f}% |")
    lines.append(f"| **Excess Coverage (Actual − Random Baseline)** | **+{sum_perf['mean_excess_coverage']*100:.2f}%** | **+{sum_dream['mean_excess_coverage']*100:.2f}%** |")
    lines.append(f"| **Std Dev Across Subjects** | {sum_perf['std_coverage']*100:.2f}% | {sum_dream['std_coverage']*100:.2f}% |")
    lines.append(f"| **5th-Percentile Subject Coverage** | {sum_perf['p5_coverage']*100:.2f}% | {sum_dream['p5_coverage']*100:.2f}% |")
    lines.append(f"| **Worst-Subject (Min) Coverage** | {sum_perf['min_coverage_worst_subject']*100:.2f}% | {sum_dream['min_coverage_worst_subject']*100:.2f}% |")
    lines.append(f"| **Max–Min Disparity Gap** | {sum_perf['max_min_disparity_gap']*100:.2f}% | {sum_dream['max_min_disparity_gap']*100:.2f}% |")
    lines.append(f"| **Subjects Meeting $\\ge 90\\%$ Target** | {sum_perf['pct_subjects_meeting_90_target']*100:.1f}% | {sum_dream['pct_subjects_meeting_90_target']*100:.1f}% |")
    lines.append("")

    pc = summary["personalized_conformal_molecule_split"]
    lines.append("## 2. Molecule-Grouped Personalized Split-Conformal Calibration (50/50 Split by Unique SMILES)")
    lines.append("")
    lines.append(f"- **Subjects Evaluated:** {pc['n_subjects']}")
    lines.append(f"- **Mean Personalized Test Coverage:** **{pc['mean_coverage']*100:.2f}%** (5th-pct: {pc['p5_coverage']*100:.2f}%, Min: {pc['min_coverage']*100:.2f}%)")
    lines.append(f"- **Mean Personalized Set Size $|C(X)|$:** **{pc['mean_set_size_out_of_6']:.2f} / 6 tags** (Random baseline: {pc['mean_set_size_out_of_6']/6*100:.1f}%, Excess coverage: **+{pc['mean_excess_coverage']*100:.2f}%**)")
    lines.append("")

    lines.append("## 3. Majority/Consensus Bias & Leakage-Free Specific Anosmia Check")
    lines.append("")
    lines.append(f"- **Consensus Alignment Bias (Spearman $\\rho$ typicality vs. `western_perfumer` coverage):** `{typ_corr_perf:.4f}`")
    lines.append(f"- **Consensus Alignment Bias (Spearman $\\rho$ typicality vs. `dream_consensus` coverage):** `{typ_corr_dream:.4f}`")
    lines.append(f"- **Held-Out Anosmic Trials (50/50 SMILES split, no test-label oracle):** {tot_an_n}")
    lines.append(f"  - Shared `dream_consensus_panel` FP Rate: **{tot_an_dream}/{tot_an_n} ({tot_an_dream/max(1,tot_an_n)*100:.1f}%)**")
    lines.append(f"  - Shared `western_perfumer` FP Rate: **{tot_an_perf}/{tot_an_n} ({tot_an_perf/max(1,tot_an_n)*100:.1f}%)**")
    lines.append(f"  - Calibration-Fitted `w_user` (`western_perfumer`) FP Rate (no oracle): **{tot_an_wuser}/{tot_an_n} ({tot_an_wuser/max(1,tot_an_n)*100:.1f}%)**")
    lines.append("")

    lines.append("## 4. Demographic Subgroup Parity (`western_perfumer` 17-Tag Model)")
    lines.append("")
    for title, tbl in [("Gender", gender_tbl), ("Age Bracket", age_tbl), ("Race", race_tbl)]:
        lines.append(f"### {title}")
        lines.append("")
        lines.append("| Group | N Subjects | Mean Coverage | Min Coverage | Mean $|C(X)|$ | Excess Coverage |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for r in tbl:
            lines.append(
                f"| {r['group']} | {r['n_subjects']} | {r['perf_mean_cov']*100:.2f}% | {r['perf_min_cov']*100:.2f}% | "
                f"{r['perf_set_size']:.2f} | +{r['perf_excess']*100:.2f}% |"
            )
        lines.append("")

    lines.append("## 5. Lowest-Coverage Subjects (`western_perfumer` Worst-Case Audit)")
    lines.append("")
    lines.append("| Subject ID | Gender | Age | Race | N Eval | 17-Tag Cov | 17-Tag $|C(X)|$ | Pers. Cov (6-Tag) | Typicality $\\rho$ |")
    lines.append("| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    for r in summary["worst_5_subjects_perfumer"]:
        pc_str = f"{r['pers_coverage']*100:.1f}%" if pd.notna(r["pers_coverage"]) else "N/A"
        tr_str = f"{r['typicality_rho']:.3f}" if pd.notna(r["typicality_rho"]) else "N/A"
        lines.append(
            f"| {r['subject_id']} | {r['gender']} | {r['age_bucket']} | {r['race']} | {r['n_pos_eval']} | "
            f"{r['perf_coverage']*100:.1f}% | {r['perf_set_size']:.2f} | {pc_str} | {tr_str} |"
        )
    lines.append("")

    REPORT_MD.write_text("\n".join(lines))
    print(f"Wrote Suite 4 report to {REPORT_MD}")


if __name__ == "__main__":
    main()
