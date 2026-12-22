#!/usr/bin/env python3
"""
Step 2: ODT Dosage-Outlier Audit + Top/Middle/Base Volatility Check
across all resolved pure aroma chemicals in the 650 Olfactorian formulas.

Checks:
  1. Stage 1 Evaporation Physics vs Real Perfumer Pyramid (Top < Middle < Base):
     - Computes log10(VP_mmHg @ 25C), single-component t_50 on blotter (22C) and skin (32C)
     - Spearman correlation & Mann-Whitney separation across Top / Middle / Base
     - Flags severe volatility mismatches (e.g. perfumer Base fading <1h or Top lasting >48h)
  2. Stage 3 ODT (Strict ML QSAR & Production) vs Real Perfumer Median Dosage (log10 ppt):
     - Correlation between predicted ODT and median usage level across molecules in >=3 formulas
     - Flags over-potent ODT outliers (high dosage, ultra-low predicted ODT -> hijack risk)
     - Flags under-potent ODT outliers (trace dosage, high predicted ODT -> invisible risk)

Outputs:
  - olfactory_data_extracted/odt_volatility_audit.csv
  - olfactory_data_extracted/odt_volatility_audit_report.md
"""

import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
for p in [ROOT, ROOT / "v3_stage1", ROOT / "v3_stage2", ROOT / "v3_stage3"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from v3_stage1.physics.stage1_simulator import Stage1MasterSimulator
from v3_stage3.models.odour_thresholds import get_odor_detection_threshold

DATA_DIR = ROOT / "olfactory_data_extracted"
IN_CHEM = DATA_DIR / "resolved_chemicals_master.csv"
OUT_CSV = DATA_DIR / "odt_volatility_audit.csv"
OUT_MD = DATA_DIR / "odt_volatility_audit_report.md"


def compute_single_t50(sim: Stage1MasterSimulator, name: str, smi: str, substrate: str, temp_c: float) -> float:
    """Compute mass half-life t_50 (hours) for a neat single component."""
    grid = [0.0, 0.05, 0.15, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 24.0, 48.0, 96.0, 240.0]
    res = sim.simulate_formula(
        [(name, 1.0, smi)],
        substrate=substrate,
        time_points_hours=grid,
        temp_celsius=temp_c,
    )
    m0 = float(res["snapshots"][0.0]["total_surface_mass_mg"])
    if m0 <= 1e-12:
        return 0.01
    half = 0.5 * m0
    prev_t, prev_m = 0.0, m0
    for t in grid[1:]:
        m_t = float(res["snapshots"][t]["total_surface_mass_mg"])
        if m_t <= half:
            if prev_m > m_t:
                frac = (prev_m - half) / (prev_m - m_t)
                return float(prev_t + frac * (t - prev_t))
            return float(t)
        prev_t, prev_m = t, m_t
    if prev_m < m0 * 0.999 and prev_m > 1e-12:
        k = -math.log(prev_m / m0) / 240.0
        if k > 1e-9:
            return min(5000.0, math.log(2.0) / k)
    return 5000.0


def main():
    t0 = time.time()
    df = pd.read_csv(IN_CHEM)
    pure = df[(df["material_class"] == "pure_chemical") & (df["smiles"].notna()) & (df["smiles"].astype(str).str.strip() != "")].copy()
    # Deduplicate by canonical SMILES (aggregate formula_count & median_ppt)
    pure = pure.sort_values("formula_count", ascending=False).drop_duplicates("smiles").reset_index(drop=True)
    print(f"Auditing {len(pure)} unique resolved pure chemicals...")

    sim = Stage1MasterSimulator()

    rows = []
    for idx, r in pure.iterrows():
        smi = str(r["smiles"]).strip()
        name = str(r["main_material_name"] or r["common_name"] or smi[:16])
        try:
            props = sim.featurize_single_molecule(smi)
            vp_log = float(props.get("log_vp_mmhg", np.nan))
            koa_log = float(props.get("log_koa", np.nan))
            mw = float(props.get("mw", r["mw"]))

            t50_blot = compute_single_t50(sim, name, smi, "blotter", 22.0)
            t50_skin = compute_single_t50(sim, name, smi, "skin", 32.0)

            phys_dict = {
                "log_vp_mmhg": vp_log,
                "log_koa": koa_log,
                "abraham_a": float(props.get("abraham_a", 0.0)),
                "abraham_b": float(props.get("abraham_b", 0.0)),
            }
            odt_ml = float(get_odor_detection_threshold(
                name, smiles=smi, phys_props=phys_dict,
                use_empirical_table=False, use_non_odorant_rules=False,
            ))
            odt_prod = float(get_odor_detection_threshold(
                name, smiles=smi, phys_props=phys_dict,
                use_empirical_table=True, use_non_odorant_rules=True,
            ))
            rows.append({
                "chem_key": r["chem_key"],
                "cas": r["cas"],
                "name": name,
                "smiles": smi,
                "mw": round(mw, 2),
                "formula_count": int(r["formula_count"]),
                "median_ppt": float(r["median_ppt"]) if pd.notna(r["median_ppt"]) else np.nan,
                "p10_ppt": float(r["p10_ppt"]) if pd.notna(r["p10_ppt"]) else np.nan,
                "p90_ppt": float(r["p90_ppt"]) if pd.notna(r["p90_ppt"]) else np.nan,
                "majority_pyramid": str(r["majority_pyramid"]) if pd.notna(r["majority_pyramid"]) else "",
                "pyramid_votes": int(r["pyramid_votes"]),
                "pyramid_agreement": float(r["pyramid_agreement"]),
                "pred_log10_vp_mmhg": round(vp_log, 3),
                "pred_log10_koa": round(koa_log, 3),
                "t50_blotter_22c_h": round(t50_blot, 3),
                "t50_skin_32c_h": round(t50_skin, 3),
                "odt_strict_ml": round(odt_ml, 3),
                "odt_prod": round(odt_prod, 3),
                "odt_is_empirical": abs(odt_prod - odt_ml) > 1e-4,
                "ml_flagged_non_odorant": odt_ml >= 4.0,
            })
        except Exception as e:
            print(f"  [WARN] Failed on {name} ({smi}): {e}")
        if (idx + 1) % 100 == 0 or (idx + 1) == len(pure):
            print(f"  Processed {idx + 1}/{len(pure)} ({time.time() - t0:.1f}s)")

    out_df = pd.DataFrame(rows)

    # ===== AUDIT 1: Volatility vs Perfumer Pyramid (Top / Middle / Base) =====
    pyr_map = {"top": 1, "middle": 2, "base": 3}
    pyr_df = out_df[
        (out_df["majority_pyramid"].isin(pyr_map.keys()))
        & (out_df["pyramid_votes"] >= 2)
        & (out_df["pyramid_agreement"] >= 0.70)
    ].copy()
    pyr_df["pyr_rank"] = pyr_df["majority_pyramid"].map(pyr_map)

    rho_vp, p_vp = spearmanr(pyr_df["pyr_rank"], -pyr_df["pred_log10_vp_mmhg"])
    rho_t50_b, p_t50_b = spearmanr(pyr_df["pyr_rank"], pyr_df["t50_blotter_22c_h"])
    rho_t50_s, p_t50_s = spearmanr(pyr_df["pyr_rank"], pyr_df["t50_skin_32c_h"])

    top_g = pyr_df[pyr_df["majority_pyramid"] == "top"]
    mid_g = pyr_df[pyr_df["majority_pyramid"] == "middle"]
    base_g = pyr_df[pyr_df["majority_pyramid"] == "base"]

    _, p_tm = mannwhitneyu(top_g["t50_blotter_22c_h"], mid_g["t50_blotter_22c_h"], alternative="less") if len(top_g) and len(mid_g) else (0, 1.0)
    _, p_mb = mannwhitneyu(mid_g["t50_blotter_22c_h"], base_g["t50_blotter_22c_h"], alternative="less") if len(mid_g) and len(base_g) else (0, 1.0)

    # Volatility outliers
    vol_base_too_fast = base_g[base_g["t50_blotter_22c_h"] < 4.0].sort_values("t50_blotter_22c_h")
    vol_top_too_slow = top_g[top_g["t50_blotter_22c_h"] > 48.0].sort_values("t50_blotter_22c_h", ascending=False)

    # ===== AUDIT 2: ODT vs Real Perfumer Median Dosage (log10 ppt) =====
    dos_df = out_df[(out_df["formula_count"] >= 3) & (out_df["median_ppt"] > 0)].copy()
    dos_df["log10_median_ppt"] = np.log10(dos_df["median_ppt"])

    # Exclude non-odorant sentinel (+6) for linear correlation, track separately
    dos_odor_ml = dos_df[dos_df["odt_strict_ml"] < 4.0].copy()
    dos_odor_prod = dos_df[dos_df["odt_prod"] < 4.0].copy()
    r_ml, pr_ml = pearsonr(dos_odor_ml["log10_median_ppt"], dos_odor_ml["odt_strict_ml"])
    rho_ml, prho_ml = spearmanr(dos_odor_ml["log10_median_ppt"], dos_odor_ml["odt_strict_ml"])
    r_pr, pr_pr = pearsonr(dos_odor_prod["log10_median_ppt"], dos_odor_prod["odt_prod"])
    rho_pr, prho_pr = spearmanr(dos_odor_prod["log10_median_ppt"], dos_odor_prod["odt_prod"])

    # Linear fit: expected_odt = slope * log10_median_ppt + intercept (using Prod ODT)
    slope, intercept = np.polyfit(dos_odor_prod["log10_median_ppt"], dos_odor_prod["odt_prod"], 1)
    out_df["log10_median_ppt"] = np.where(out_df["median_ppt"] > 0, np.log10(out_df["median_ppt"]), np.nan)
    out_df["expected_odt_from_dosage"] = np.round(slope * out_df["log10_median_ppt"] + intercept, 3)
    out_df["odt_ml_residual"] = np.round(out_df["odt_strict_ml"] - out_df["expected_odt_from_dosage"], 3)
    out_df["odt_prod_residual"] = np.round(out_df["odt_prod"] - out_df["expected_odt_from_dosage"], 3)

    out_df.to_csv(OUT_CSV, index=False)

    # Top outliers (among materials used in >= 3 formulas)
    aud_sub = out_df[(out_df["formula_count"] >= 3) & (out_df["median_ppt"] > 0)].copy()
    false_non_odorants = aud_sub[aud_sub["ml_flagged_non_odorant"]].sort_values("formula_count", ascending=False)
    over_potent = aud_sub[aud_sub["odt_prod"] < 4.0].sort_values("odt_prod_residual").head(20)
    under_potent = aud_sub[aud_sub["odt_prod"] < 4.0].sort_values("odt_prod_residual", ascending=False).head(20)

    # Write Markdown report
    lines = [
        "# Olfactorian 650-Formula Audit: Stage 1 Volatility & Stage 3 ODT Sanity Check",
        "",
        f"- **Unique Resolved Pure Aroma Chemicals Audited:** {len(out_df)}",
        f"- **Runtime:** {time.time() - t0:.1f}s",
        f"- **Full Audit Table:** [odt_volatility_audit.csv](file://{OUT_CSV})",
        "",
        "---",
        "",
        "## 1. Stage 1 Evaporation Physics vs. Perfumer Pyramid (`Top < Middle < Base`)",
        f"- **Evaluated Chemicals** (`pyramid_votes >= 2`, `agreement >= 70%`): **N = {len(pyr_df)}** (`Top = {len(top_g)}`, `Middle = {len(mid_g)}`, `Base = {len(base_g)}`)",
        f"- **Spearman ρ (`Pyramid Rank` vs `-log10 VP`):** **`{rho_vp:.4f}`** (`p = {p_vp:.2e}`)",
        f"- **Spearman ρ (`Pyramid Rank` vs `Blotter 22°C t_50`):** **`{rho_t50_b:.4f}`** (`p = {p_t50_b:.2e}`)",
        f"- **Spearman ρ (`Pyramid Rank` vs `Skin 32°C t_50`):** **`{rho_t50_s:.4f}`** (`p = {p_t50_s:.2e}`)",
        f"- **Mann-Whitney separation (Blotter `t_50`):** Top < Middle `p = {p_tm:.2e}`, Middle < Base `p = {p_mb:.2e}`",
        "",
        "| Perfumer Tier | N | Median `log10(VP_mmHg)` | Median Blotter `22°C` `t_50` | Median Skin `32°C` `t_50` | Median MW |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lbl, g in [("Top", top_g), ("Middle (Heart)", mid_g), ("Base", base_g)]:
        lines.append(
            f"| **{lbl}** | {len(g)} | `{g['pred_log10_vp_mmhg'].median():.2f}` | `{g['t50_blotter_22c_h'].median():.1f}h` | `{g['t50_skin_32c_h'].median():.1f}h` | `{g['mw'].median():.1f}` |"
        )

    lines += [
        "",
        f"### Stage 1 Volatility Outliers (`Base` with Blotter `t_50 < 4h`: {len(vol_base_too_fast)} | `Top` with Blotter `t_50 > 48h`: {len(vol_top_too_slow)})",
        "",
        "**Perfumer Base Notes Predicted Too Fast (`t_50_blotter < 4h`):**",
        "| Name | CAS | Formulas | MW | `log10(VP)` | Blotter `t_50` | Skin `t_50` |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, x in vol_base_too_fast.head(15).iterrows():
        lines.append(f"| {x['name']} | {x['cas']} | {x['formula_count']} | {x['mw']:.1f} | {x['pred_log10_vp_mmhg']:.2f} | {x['t50_blotter_22c_h']:.2f}h | {x['t50_skin_32c_h']:.2f}h |")

    lines += [
        "",
        "**Perfumer Top Notes Predicted Too Slow (`t_50_blotter > 48h`):**",
        "| Name | CAS | Formulas | MW | `log10(VP)` | Blotter `t_50` | Skin `t_50` |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, x in vol_top_too_slow.head(15).iterrows():
        lines.append(f"| {x['name']} | {x['cas']} | {x['formula_count']} | {x['mw']:.1f} | {x['pred_log10_vp_mmhg']:.2f} | {x['t50_blotter_22c_h']:.1f}h | {x['t50_skin_32c_h']:.1f}h |")

    lines += [
        "",
        "---",
        "",
        "## 2. Stage 3 ODT vs. Real Perfumer Median Dosage (`formula_count >= 3`, N = " + str(len(dos_df)) + ")",
        f"- **Strict ML ODT vs `log10(median_ppt)`** (excluding {len(false_non_odorants)} ML-flagged non-odorants): Pearson **`r = {r_ml:.4f}`** (`p = {pr_ml:.2e}`), Spearman **`ρ = {rho_ml:.4f}`** (`p = {prho_ml:.2e}`)",
        f"- **Production ODT vs `log10(median_ppt)`**: Pearson **`r = {r_pr:.4f}`** (`p = {pr_pr:.2e}`), Spearman **`ρ = {rho_pr:.4f}`** (`p = {prho_pr:.2e}`)",
        f"- **Fitted dosage-to-ODT relation:** `expected_ODT = {slope:.3f} * log10(median_ppt) + ({intercept:.3f})`",
        f"- **Active Perfumery Chemicals Falsely Flagged Non-Odorant by Strict ML (`ODT >= 4.0`):** **{len(false_non_odorants)} / {len(dos_df)}** ({100*len(false_non_odorants)/max(1,len(dos_df)):.1f}%)",
        "",
    ]

    if len(false_non_odorants):
        lines += [
            "### False Non-Odorants Flagged by Strict ML (`formula_count >= 3`, `odt_strict_ml >= 4.0`)",
            "| Name | CAS | Formulas | Median ppt | MW | `log10(VP)` | Strict ML ODT | Prod ODT |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for _, x in false_non_odorants.head(20).iterrows():
            lines.append(f"| {x['name']} | {x['cas']} | {x['formula_count']} | {x['median_ppt']:.2f} | {x['mw']:.1f} | {x['pred_log10_vp_mmhg']:.2f} | {x['odt_strict_ml']:.2f} | {x['odt_prod']:.2f} |")
        lines.append("")

    lines += [
        "### Top 15 Over-Potent ODT Outliers (High Perfumer Dosage, Ultra-Low Predicted ODT -> Formula Hijack Risk)",
        "| Name | CAS | Formulas | Median ppt | Prod ODT | ML ODT | Expected ODT | Residual (dec) | Empirical? |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for _, x in over_potent.head(15).iterrows():
        lines.append(f"| {x['name']} | {x['cas']} | {x['formula_count']} | {x['median_ppt']:.2f} | {x['odt_prod']:.2f} | {x['odt_strict_ml']:.2f} | {x['expected_odt_from_dosage']:.2f} | **{x['odt_prod_residual']:+.2f}** | {'Yes' if x['odt_is_empirical'] else 'ML'} |")

    lines += [
        "",
        "### Top 15 Under-Potent ODT Outliers (Trace Perfumer Dosage, High Predicted ODT -> Risk of Going Silent)",
        "| Name | CAS | Formulas | Median ppt | Prod ODT | ML ODT | Expected ODT | Residual (dec) | Empirical? |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for _, x in under_potent.head(15).iterrows():
        lines.append(f"| {x['name']} | {x['cas']} | {x['formula_count']} | {x['median_ppt']:.3f} | {x['odt_prod']:.2f} | {x['odt_strict_ml']:.2f} | {x['expected_odt_from_dosage']:.2f} | **{x['odt_prod_residual']:+.2f}** | {'Yes' if x['odt_is_empirical'] else 'ML'} |")

    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"\nWrote audit CSV: {OUT_CSV}")
    print(f"Wrote audit report: {OUT_MD}")
    print(f"SUMMARY: Pyramid rho(VP)={rho_vp:.4f}, rho(t50_blot)={rho_t50_b:.4f}, rho(t50_skin)={rho_t50_s:.4f} | Dosage-ODT r(ML)={r_ml:.4f}, r(Prod)={r_pr:.4f} | False non-odorants={len(false_non_odorants)}/{len(dos_df)}")


if __name__ == "__main__":
    main()
