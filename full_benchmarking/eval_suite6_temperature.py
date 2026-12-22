#!/usr/bin/env python3
"""
Suite 6 Benchmark: Overall Temperature Sensitivity & Stability (Zero Cherry-Picking)
===================================================================================
Sweeps 5 temperatures [15.0, 22.0, 32.0, 37.0, 45.0] °C across:
  1. Single-molecule physical flux & evaporation monotonicity + NIST Antoine curve check
     (Water & Ethanol verified NIST Antoine parameters across 15–45 °C).
  2. ALL 34 actual crossover formulas in bench3.json (strict audible dominance on
     a fine time grid; checks strict acceleration t_cross(15°C) > t_cross(45°C)
     and monotonic non-increasing across T).
  3. ALL 35 formulas in bench1.json (zero cherry-picking — includes all failing cases!),
     evaluated with Strict ML Mode (`use_empirical_refs=False`, `use_empirical_odt_table=False`,
     `use_heuristic_overrides=False`) and Suite 1's strict interior non-overlapping sampling.

Saves:
  - /d-drive/research work/odour/full_benchmarking/bench6.json
  - /d-drive/research work/odour/full_benchmarking/benchmark_results_suite6.md
"""

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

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

from v3_stage3.models.user_semantic_engine import UserSemanticEngine
from eval_bench1_and_bench3 import (
    init_western_perfumer,
    match_broad,
    norm_mol_name,
    predict_at_times,
    sample_interior_points,
    to_engine_formula,
)

BENCH_DIR = WORKSPACE_ROOT / "full_benchmarking"
BENCH1_PATH = BENCH_DIR / "bench1.json"
BENCH3_PATH = BENCH_DIR / "bench3.json"
BENCH6_JSON = BENCH_DIR / "bench6.json"
REPORT_MD = BENCH_DIR / "benchmark_results_suite6.md"

TEMPS = [15.0, 22.0, 32.0, 37.0, 45.0]

SINGLE_MOLS_5 = [
    ("Limonene", "CC1=CCC(CC1)C(=C)C", "top_odorant"),
    ("Linalool", "CC(=CCC[C@@](C)(C=C)O)C", "heart_odorant"),
    ("Vanillin", "COC1=C(C=CC(=C1)C=O)O", "base_odorant"),
    ("Water", "O", "volatile_non_odorant"),
    ("Dipropylene Glycol", "CC(O)COCC(C)O", "carrier"),
]

# Verified NIST / Stull Antoine parameters: log10(P_mmHg) = A - B / (T_C + C)
ANTOINE_REFS = [
    ("Water", "O", 8.07131, 1730.63, 233.426),
    ("Ethanol", "CCO", 8.20417, 1642.89, 230.300),
]


def main():
    t0 = time.time()
    engine = UserSemanticEngine(
        device="cpu",
        use_empirical_refs=False,
        use_empirical_odt_table=False,
        use_non_odorant_rules=True,
        use_heuristic_overrides=False,
    )
    user = init_western_perfumer(engine)

    bench1 = json.loads(BENCH1_PATH.read_text())
    bench3 = json.loads(BENCH3_PATH.read_text())
    crossovers_all = [c for c in bench3 if c.get("crossover_expected")]

    # 1. Single-molecule physical monotonicity + NIST Antoine VP(T) validation
    single_results = []
    for name, smi, role in SINGLE_MOLS_5:
        fluxes = []
        rem4_list = []
        for tc in TEMPS:
            sim_res = engine.sim.simulate_formula(
                [(name, 1.0, smi)],
                substrate="blotter",
                time_points_hours=[0.0, 1.0, 4.0],
                temp_celsius=tc,
            )
            c0 = sim_res["snapshots"][0.0]["components"][name]
            c4 = sim_res["snapshots"][4.0]["components"][name]
            m0 = max(1e-9, float(c0.get("mass_remaining_mg", 1.0)))
            fluxes.append(float(c0["emission_rate_ug_s"]))
            rem4_list.append(float(c4.get("mass_remaining_mg", 0.0)) / m0)

        flux_mono = all(fluxes[i] <= fluxes[i + 1] + 1e-12 for i in range(len(TEMPS) - 1)) and (fluxes[-1] > fluxes[0])
        evap_mono = all(rem4_list[i] >= rem4_list[i + 1] - 1e-12 for i in range(len(TEMPS) - 1))
        single_results.append({
            "name": name,
            "role": role,
            "flux_0h_by_temp": fluxes,
            "rem_4h_by_temp": rem4_list,
            "flux_monotonic_increasing": flux_mono,
            "evap_monotonic_non_increasing": evap_mono,
        })

    antoine_errs = []
    antoine_rows = []
    for name, smi, A, B, C in ANTOINE_REFS:
        props = engine.sim.featurize_single_molecule(smi)
        dh = engine.sim.escape_ode_engine.compute_enthalpy_vaporization_j_mol(
            props["bp_celsius"], 298.15,
            abraham_a=props["abraham_a"], abraham_b=props["abraham_b"],
            dipole_debye=props["xtb_dipole_debye"], is_carboxylic_acid=props["is_carboxylic_acid"],
        )
        for tc in TEMPS:
            exp_lvp = A - B / (tc + C)
            pred_vp = engine.sim.escape_ode_engine.compute_temperature_scaled_vp(
                props["p_vap_mmhg"], props["bp_celsius"], tc + 273.15, delta_h_vap_j_mol=dh
            )
            pred_lvp = math.log10(max(1e-12, pred_vp))
            err = abs(pred_lvp - exp_lvp)
            antoine_errs.append(err)
            antoine_rows.append({
                "name": name, "temp_c": tc,
                "exp_log_vp_mmHg": round(exp_lvp, 4),
                "pred_log_vp_mmHg": round(pred_lvp, 4),
                "abs_err": round(err, 4),
            })

    # 2. Crossover time shift across ALL actual crossovers on fine grid
    cross_grid = [0.0, 0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 18.0, 24.0, 36.0]
    crossover_results = []
    for item in crossovers_all:
        ftup = to_engine_formula(item["formula"])
        dom_a = norm_mol_name(item["phase_a_initial"]["dominant_molecule"])
        dom_b = norm_mol_name(item["phase_b_after_crossover"]["dominant_molecule"])
        t_cross_by_temp: List[Optional[float]] = []
        for tc in TEMPS:
            preds = predict_at_times(engine, user, ftup, cross_grid, str(item.get("substrate", "blotter")), tc)
            seen_a = False
            t_cross = None
            for t in cross_grid:
                dn = norm_mol_name(preds[t]["dominant_component"])
                if dn == "none (sub-threshold)":
                    continue
                if dn == dom_a:
                    seen_a = True
                elif seen_a and dn == dom_b:
                    t_cross = t
                    break
            t_cross_by_temp.append(t_cross)

        valid_t = [t for t in t_cross_by_temp if t is not None]
        accel_mono = (len(valid_t) >= 2) and all(valid_t[i] >= valid_t[i + 1] for i in range(len(valid_t) - 1))
        strict_accel = accel_mono and (len(valid_t) >= 2) and (valid_t[0] > valid_t[-1])
        crossover_results.append({
            "id": item["id"],
            "title": item["title"],
            "t_cross_by_temp": t_cross_by_temp,
            "accelerates_monotonic": accel_mono,
            "strict_acceleration_15_to_45": strict_accel,
        })

    # 3. Note accuracy stability across TEMPS on ALL 35 bench1 formulas (zero cherry-picking)
    note_acc_by_temp: Dict[float, Dict[str, Any]] = {}
    for tc in TEMPS:
        t_hits = h_hits = b_hits = all_hits = any_hits = 0
        for item in bench1:
            ftup = to_engine_formula(item["formula"])
            exp = item["expected_notes"]
            top_pts, _ = sample_interior_points(exp["top"]["time_window_hours"], is_top=True)
            heart_pts, _ = sample_interior_points(exp["heart"]["time_window_hours"], is_top=False)
            base_pts, _ = sample_interior_points(exp["base"]["time_window_hours"], is_top=False)
            all_pts = sorted(set(top_pts + heart_pts + base_pts))

            preds = predict_at_times(engine, user, ftup, all_pts, str(item.get("substrate", "blotter")), tc)
            ok_t = (sum(int(match_broad(preds[t]["smell_name"], preds[t]["active_tags"], exp["top"]["broad"], preds[t]["coarse_parents"])[1]) for t in top_pts) * 2 >= len(top_pts))
            ok_h = (sum(int(match_broad(preds[t]["smell_name"], preds[t]["active_tags"], exp["heart"]["broad"], preds[t]["coarse_parents"])[1]) for t in heart_pts) * 2 >= len(heart_pts))
            ok_b = (sum(int(match_broad(preds[t]["smell_name"], preds[t]["active_tags"], exp["base"]["broad"], preds[t]["coarse_parents"])[1]) for t in base_pts) * 2 >= len(base_pts))
            t_hits += int(ok_t)
            h_hits += int(ok_h)
            b_hits += int(ok_b)
            all_hits += int(ok_t and ok_h and ok_b)
            any_hits += int(ok_t or ok_h or ok_b)

        n = len(bench1)
        note_acc_by_temp[tc] = {
            "n": n,
            "top": t_hits / n,
            "heart": h_hits / n,
            "base": b_hits / n,
            "all_3": all_hits / n,
            "at_least_1": any_hits / n,
        }

    BENCH6_JSON.write_text(json.dumps({
        "temps": TEMPS,
        "single_molecule_monotonicity": single_results,
        "antoine_validation": {"mae_log10_vp": float(np.mean(antoine_errs)), "rows": antoine_rows},
        "crossover_acceleration": crossover_results,
        "note_accuracy_by_temp_all_35": note_acc_by_temp,
    }, indent=2))

    elapsed = time.time() - t0
    flux_ok_n = sum(1 for r in single_results if r["flux_monotonic_increasing"])
    evap_ok_n = sum(1 for r in single_results if r["evap_monotonic_non_increasing"])
    cross_mono_n = sum(1 for r in crossover_results if r["accelerates_monotonic"])
    cross_strict_n = sum(1 for r in crossover_results if r["strict_acceleration_15_to_45"])
    n_cross = len(crossover_results)

    lines: List[str] = []
    lines.append("# AuraSense Benchmark Report: Suite 6 (Overall Temperature Sensitivity — Full 35 Formulas)")
    lines.append("")
    lines.append(f"- **Runtime:** {elapsed:.2f}s (CPU, Strict ML Mode, Temperature Sweep: `{TEMPS}` °C)")
    lines.append("- **Protocol Fixes Applied:** Evaluates **all 35 `bench1.json` formulas** (removing cherry-picked omission of failing cases), evaluates **all 34 actual crossovers** in `bench3.json` with strict audible dominance and fine grid (`t_cross(15°C) > t_cross(45°C)`), and validates Clausius-Clapeyron `VP(T)` against NIST Antoine curves.")
    lines.append("")

    lines.append("## 1. Physical Temperature Monotonicity & NIST Antoine Validation")
    lines.append("")
    lines.append(f"- **Headspace Flux Strictly Increasing ($15\\to 45^\\circ\\text{{C}}$):** {flux_ok_n}/5 ({flux_ok_n/5*100:.1f}%)")
    lines.append(f"- **4h Remaining Mass Monotonic Non-Increasing ($15\\to 45^\\circ\\text{{C}}$):** {evap_ok_n}/5 ({evap_ok_n/5*100:.1f}%)")
    lines.append(f"- **NIST Antoine $\\log_{{10}} P_{{\\text{{vap}}}}(T)$ MAE (Water + Ethanol, 15–45 °C):** **{np.mean(antoine_errs):.3f}** log10 mmHg")
    lines.append(f"- **Crossover Acceleration Monotonic Non-Increasing:** {cross_mono_n}/{n_cross} ({cross_mono_n/max(1,n_cross)*100:.1f}%)")
    lines.append(f"- **Crossover Strictly Accelerated ($t_{{\\text{{cross}}}}(15^\\circ\\text{{C}}) > t_{{\\text{{cross}}}}(45^\\circ\\text{{C}})$):** **{cross_strict_n}/{n_cross} ({cross_strict_n/max(1,n_cross)*100:.1f}%)**")
    lines.append("")

    lines.append("### Crossover Time $t_{\\text{cross}}$ (hours) vs. Temperature (All 34 Crossovers)")
    lines.append("")
    lines.append("| Crossover Case | 15°C | 22°C | 32°C | 37°C | 45°C | Mono | Strict (`15>45`) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |")
    for r in crossover_results:
        vals = [f"{v}h" if v is not None else "None" for v in r["t_cross_by_temp"]]
        lines.append(
            f"| {r['id']} | {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} | {vals[4]} | "
            f"{'✓' if r['accelerates_monotonic'] else '✗'} | {'✓' if r['strict_acceleration_15_to_45'] else '✗'} |"
        )
    lines.append("")

    lines.append("## 2. Broad Note Accuracy Stability Across Temperatures (ALL 35 `bench1.json` Formulas — Majority-of-Interior)")
    lines.append("")
    lines.append("| Temp (°C) | N | Top | Heart | Base | All 3 Correct | >= 1 Correct |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for tc in TEMPS:
        m = note_acc_by_temp[tc]
        lines.append(
            f"| {tc:.1f} | {m['n']} | {m['top']*100:.1f}% | {m['heart']*100:.1f}% | {m['base']*100:.1f}% | {m['all_3']*100:.1f}% | {m['at_least_1']*100:.1f}% |"
        )
    lines.append("")

    REPORT_MD.write_text("\n".join(lines))
    print(f"Wrote Suite 6 report to {REPORT_MD}")


if __name__ == "__main__":
    main()
