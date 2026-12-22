#!/usr/bin/env python3
"""
Evaluator for Suite 7: Dynamic Environment Temperature Interpolation T(t)
=========================================================================
Zero-cherry-picking benchmark testing time-varying piecewise-linear temperature
schedules across 7 quantitative pillars:
  1. Dataset Validity, Piecewise-Linear Checkpoint Accuracy & Invalid Input Rejection
  2. Mass Conservation, Monotonic Depletion & C (run_ode_segment) vs Python Fallback Parity
  3. ODE Discretization Convergence (Isolated dT=0.25->0.05C Chunking & Combined dt=10->2s, dT=0.25->0.05C)
  4. Thermodynamic Isothermal Sandwich Bounds & Crossover Timing Shifts
  5. Dynamic Thermal Phenomena (Thermal Re-Bloom, Cooling Preservation, Multi-Peak Reversible Legs,
     Paired Path-Dependence Controls, Flat-Ramp Equivalence & Non-Odorant Controls)
  6. Dynamic Time Grid Critical-Point Capture & Semantic Accuracy (Strict ML vs Production Hybrid)
  7. Wall-Clock Runtime Latency Benchmark (C Segmented vs Pure-Python Fallback)

Outputs:
  - full_benchmarking/bench7_results.json
  - full_benchmarking/benchmark_results_suite7.md
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import numpy as np
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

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

from v3_stage1.physics.escape_ode import EscapeODEEngine, normalize_temp_profile
from v3_stage3.models.odour_thresholds import get_odor_detection_threshold
from v3_stage3.models.user_semantic_engine import UserSemanticEngine
from eval_bench1_and_bench3 import (
    init_western_perfumer,
    match_broad,
    norm_mol_name,
    to_engine_formula,
    validate_formula,
)

BENCH_DIR = WORKSPACE_ROOT / "full_benchmarking"
BENCH7_PATH = BENCH_DIR / "bench7.json"
BENCH7_OUT_JSON = BENCH_DIR / "bench7_results.json"
REPORT_MD = BENCH_DIR / "benchmark_results_suite7.md"


def build_ode_components(sim: Any, formula_tuples: List[Tuple[str, float, str]]) -> List[Dict[str, Any]]:
    comp_inputs = []
    for name, frac, smi in formula_tuples:
        m_props = sim.featurize_single_molecule(smi)
        comp_inputs.append({
            "id": name,
            "smiles": m_props["smiles"],
            "initial_fraction": frac,
            "mw": m_props["mw"],
            "is_carboxylic_acid": m_props.get("is_carboxylic_acid", False),
            "is_macrocyclic": m_props.get("is_macrocyclic", False),
            "fsp3": m_props.get("fsp3", 0.5),
            "p_vap_mmhg": m_props["p_vap_mmhg"],
            "bp_celsius": m_props["bp_celsius"],
            "abraham_a": m_props["abraham_a"],
            "abraham_b": m_props["abraham_b"],
            "dipole_debye": m_props["xtb_dipole_debye"],
            "log_koa": m_props["log_koa"],
            "fsg_vol": m_props["fsg_vol"],
            "k_deg": m_props["k_deg_per_hour"],
        })
    return comp_inputs


def predict_at_times_profile(
    engine: UserSemanticEngine,
    user: Any,
    formula_tuples: List[Tuple[str, float, str]],
    time_points: List[float],
    substrate: str,
    temp_profile: Optional[Any] = None,
    temp_celsius: Optional[float] = None,
) -> Dict[float, Dict[str, Any]]:
    schedule = normalize_temp_profile(
        temp_profile=temp_profile,
        temp_celsius=temp_celsius,
        substrate=substrate,
    )
    uniq_t = sorted(set([0.0] + [round(float(t), 4) for t in time_points]))
    raw_traj = engine.encode_formula_trajectory(
        formula=formula_tuples,
        time_points_hours=uniq_t,
        substrate=substrate,
        temp_celsius=temp_celsius,
        temp_profile=schedule,
    )

    prev_tag_name = None
    max_intensity_envelope = None
    prev_flux = None
    prev_temp_c = None
    out: Dict[float, Dict[str, Any]] = {}

    for t_hr in uniq_t:
        snap = raw_traj[t_hr]
        z_t = snap["z_manifold_norm"]
        comp_states = snap.get("component_physical_states", {})
        curr_flux = float(snap.get("total_headspace_emission_ug_s", 0.0))
        curr_temp_c = round(float(snap.get("temp_celsius", schedule.temp_c_at(t_hr))), 2)
        warming_bloom = (
            not schedule.is_constant
            and prev_temp_c is not None
            and curr_temp_c > prev_temp_c + 0.1
            and prev_flux is not None
            and curr_flux > prev_flux * 1.005
        )
        if (prev_flux is not None and curr_flux > prev_flux * 1.05) or warming_bloom:
            max_intensity_envelope = None

        avg_ox = sum(snap["autoxidation_levels"].values()) / max(1, len(snap["autoxidation_levels"]))
        autox_pct = round(avg_ox * 100.0, 2)

        single_scent = engine.predict_single_scent_at_t(
            snap=snap,
            user=user,
            prev_tag_name=prev_tag_name,
            max_intensity_envelope=max_intensity_envelope,
            autoxidation_pct=autox_pct,
            include_specialists=True,
        )
        prev_tag_name = single_scent.pop("_raw_tag", None)
        single_scent.pop("_score", None)
        max_intensity_envelope = single_scent["intensity_pct"]
        prev_flux = curr_flux
        prev_temp_c = curr_temp_c

        tag_preds = user.predict_tags(
            z_t,
            alpha=0.10,
            physical_states=comp_states,
            autoxidation_pct=autox_pct,
            v4_comp_sem=snap.get("v4_component_semantics"),
            occupancy_weights=snap.get("occupancy_weights"),
        )
        if autox_pct < 5.0:
            tag_preds["active_tags"] = [
                t for t in tag_preds["active_tags"] if "oxid" not in t["tag_name"].lower()
            ]

        comp_oavs: Dict[str, float] = {}
        global_max_oav = 0.0
        for c_name, c_data in comp_states.items():
            log_c = float(c_data.get("mucus_log10_c", -12.0))
            odt = get_odor_detection_threshold(
                c_name,
                smiles=c_data.get("smiles", ""),
                use_empirical_table=engine.use_empirical_odt_table,
                use_non_odorant_rules=engine.use_non_odorant_rules,
            )
            c_oav = 10.0 ** (log_c - odt)
            comp_oavs[c_name] = c_oav
            if c_oav > global_max_oav:
                global_max_oav = c_oav

        occ_weights = snap["occupancy_weights"]
        audible_comps = {k: v for k, v in occ_weights.items() if comp_oavs.get(k, 0.0) >= 1.0}
        if global_max_oav < 1.0 or not audible_comps:
            dom_name = "None (Sub-threshold)"
        else:
            dom_name = max(audible_comps.items(), key=lambda x: x[1])[0]

        active_tag_names = [t["tag_name"] for t in tag_preds["active_tags"]]
        out[t_hr] = {
            "time_hours": float(t_hr),
            "temp_celsius": curr_temp_c,
            "total_surface_mass_mg": float(snap.get("total_surface_mass_mg", 0.0)),
            "total_headspace_emission_ug_s": curr_flux,
            "component_physical_states": comp_states,
            "smell_name": single_scent["smell_name"],
            "coarse_parents": list(single_scent.get("coarse_parents", [])),
            "intensity_pct": float(single_scent["intensity_pct"]),
            "active_tags": active_tag_names,
            "dominant_component": dom_name,
            "occupancy_weights": occ_weights,
            "comp_oavs": comp_oavs,
            "global_max_oav": global_max_oav,
        }
    return out


def find_crossover_time(
    preds: Dict[float, Dict[str, Any]],
    grid_hours: List[float],
    phase_a: str,
    phase_b: str,
) -> Optional[float]:
    dom_a = norm_mol_name(phase_a)
    dom_b = norm_mol_name(phase_b)
    seen_a = False
    for t in sorted(grid_hours):
        dn = norm_mol_name(preds[round(float(t), 4)]["dominant_component"])
        if dn == "none (sub-threshold)":
            continue
        if dn == dom_a:
            seen_a = True
        elif seen_a and dn == dom_b:
            return float(t)
    return None


def sample_temp_bounds(schedule: Any, max_hr: float) -> Tuple[float, float, float]:
    ts = np.linspace(0.0, max_hr, 1001)
    vals = [schedule.temp_c_at(float(t)) for t in ts]
    for kf_t, _ in schedule.keyframes:
        if 0.0 <= kf_t <= max_hr:
            vals.append(schedule.temp_c_at(float(kf_t)))
            if kf_t > 1e-6:
                vals.append(schedule.temp_c_at(float(kf_t) - 1e-6))
    mean_t = float(np.trapezoid([schedule.temp_c_at(float(t)) for t in ts], ts) / max(1e-9, max_hr))
    return float(min(vals)), float(max(vals)), mean_t


def compute_discretization_diff(
    res_coarse: Dict[str, Any],
    res_ref: Dict[str, Any],
    eval_times: List[float],
) -> Tuple[float, float, float]:
    """Return (max_rel_mass_err_pct, mean_rel_mass_err_pct, max_abs_log10_flux_diff)."""
    rel_mass_errs: List[float] = []
    log_flux_errs: List[float] = []
    for t in eval_times:
        m_c = float(res_coarse["snapshots"][t]["total_surface_mass_mg"])
        m_r = float(res_ref["snapshots"][t]["total_surface_mass_mg"])
        if m_r >= 0.05:
            rel_mass_errs.append(abs(m_c - m_r) / m_r * 100.0)
        f_c = float(res_coarse["snapshots"][t]["total_headspace_emission_ug_s"])
        f_r = float(res_ref["snapshots"][t]["total_headspace_emission_ug_s"])
        if f_r >= 1e-4 and f_c > 0.0:
            log_flux_errs.append(abs(math.log10(f_c) - math.log10(f_r)))
    max_rel_m = max(rel_mass_errs) if rel_mass_errs else 0.0
    mean_rel_m = float(np.mean(rel_mass_errs)) if rel_mass_errs else 0.0
    max_log_f = max(log_flux_errs) if log_flux_errs else 0.0
    return max_rel_m, mean_rel_m, max_log_f


ANTOINE_REFS = [
    ("Water", "O", 8.07131, 1730.63, 233.426),
    ("Ethanol", "CCO", 8.20417, 1642.89, 230.300),
]


def evaluate_nist_antoine_ramps(sim: Any) -> Dict[str, Any]:
    """Compare Stage 1 VP(T(t)) against NIST Antoine curves across warming/cooling/extreme ramps."""
    ramps = [
        ("warming_15_to_45C", {"mode": "ramp", "t_start_hours": 0.0, "t_end_hours": 4.0, "temp_start_c": 15.0, "temp_end_c": 45.0}, True),
        ("cooling_45_to_15C", {"mode": "ramp", "t_start_hours": 0.0, "t_end_hours": 4.0, "temp_start_c": 45.0, "temp_end_c": 15.0}, True),
        ("extreme_m5_to_65C", {"mode": "ramp", "t_start_hours": 0.0, "t_end_hours": 4.0, "temp_start_c": -5.0, "temp_end_c": 65.0}, False),
    ]
    ts = np.linspace(0.0, 4.0, 21)
    rows: List[Dict[str, Any]] = []
    std_errs: List[float] = []
    ext_errs: List[float] = []
    for label, prof, is_std in ramps:
        sched = normalize_temp_profile(temp_profile=prof, substrate="blotter")
        for name, smi, A, B, C in ANTOINE_REFS:
            props = sim.featurize_single_molecule(smi)
            dh = sim.escape_ode_engine.compute_enthalpy_vaporization_j_mol(
                props["bp_celsius"],
                298.15,
                abraham_a=props["abraham_a"],
                abraham_b=props["abraham_b"],
                dipole_debye=props["xtb_dipole_debye"],
                is_carboxylic_acid=props["is_carboxylic_acid"],
            )
            errs = []
            max_err = 0.0
            for t_hr in ts:
                tc = sched.temp_c_at(float(t_hr))
                exp_lvp = A - B / (tc + C)
                pred_vp = sim.escape_ode_engine.compute_temperature_scaled_vp(
                    props["p_vap_mmhg"], props["bp_celsius"], tc + 273.15, delta_h_vap_j_mol=dh
                )
                err = abs(math.log10(max(1e-12, pred_vp)) - exp_lvp)
                errs.append(err)
                max_err = max(max_err, err)
            mae = float(np.mean(errs))
            (std_errs if is_std else ext_errs).extend(errs)
            rows.append({
                "ramp": label,
                "molecule": name,
                "temp_range_c": f"{sched.temp_c_at(0.0):.0f}->{sched.temp_c_at(4.0):.0f}",
                "mae_log10_mmhg": round(mae, 4),
                "max_err_log10_mmhg": round(max_err, 4),
                "n_samples": len(errs),
            })
    return {
        "mae_15_45_log10_mmhg": round(float(np.mean(std_errs)), 4),
        "mae_extreme_m5_65_log10_mmhg": round(float(np.mean(ext_errs)), 4),
        "rows": rows,
    }


def collect_case_eval_times(case: Dict[str, Any]) -> List[float]:
    times = {0.0}
    for cp in case.get("expected_temp_checkpoints", []):
        times.add(round(float(cp["t_hours"]), 4))
    for t in case.get("sandwich_eval_hours", []):
        times.add(round(float(t), 4))
    for leg in case.get("flux_legs", []):
        times.add(round(float(leg["t_a"]), 4))
        times.add(round(float(leg["t_b"]), 4))
    if "warming_depletion_check" in case:
        times.add(round(float(case["warming_depletion_check"]["t_hours"]), 4))
    if "cooling_preservation_check" in case:
        times.add(round(float(case["cooling_preservation_check"]["t_hours"]), 4))
    if "crossover_check" in case:
        for t in case["crossover_check"]["grid_hours"]:
            times.add(round(float(t), 4))
    for ph in case.get("expected_semantic_phases", []):
        times.add(round(float(ph["t_hours"]), 4))
    return sorted(times)


def main() -> None:
    t_bench_start = time.time()
    bench7 = json.loads(BENCH7_PATH.read_text(encoding="utf-8"))
    cases = bench7["cases"]
    pairs = bench7["paired_path_dependence_controls"]
    const_sweep = bench7.get("constant_temp_sweep_control")
    invalid_cases = bench7["invalid_profile_rejection_cases"]

    # Initialize both Production Hybrid and Strict ML engines
    engine_hybrid = UserSemanticEngine(
        device="cpu",
        use_empirical_refs=True,
        use_empirical_odt_table=True,
        use_non_odorant_rules=True,
        use_heuristic_overrides=True,
    )
    user_hybrid = init_western_perfumer(engine_hybrid)

    engine_ml = UserSemanticEngine(
        device="cpu",
        use_empirical_refs=False,
        use_empirical_odt_table=False,
        use_non_odorant_rules=True,
        use_heuristic_overrides=False,
    )
    user_ml = init_western_perfumer(engine_ml)

    # Pre-featurize all unique molecules once
    for c in cases:
        for item in c["formula"]:
            engine_hybrid.sim.featurize_single_molecule(item["smiles"])
            engine_ml.sim.featurize_single_molecule(item["smiles"])

    # -------------------------------------------------------------------------
    # Pillar 1b: Invalid Profile Rejection Checks
    # -------------------------------------------------------------------------
    invalid_results = []
    for inv in invalid_cases:
        rejected = False
        err_msg = ""
        try:
            normalize_temp_profile(temp_profile=inv["temp_profile"], substrate="blotter")
        except ValueError as ve:
            rejected = True
            err_msg = str(ve)
        invalid_results.append({"id": inv["id"], "rejected": rejected, "error": err_msg})

    # -------------------------------------------------------------------------
    # Per-Case Evaluation across Pillars 1-6
    # -------------------------------------------------------------------------
    case_reports: Dict[str, Dict[str, Any]] = {}
    hybrid_preds_by_id: Dict[str, Dict[float, Dict[str, Any]]] = {}
    ml_preds_by_id: Dict[str, Dict[float, Dict[str, Any]]] = {}
    c_latencies_ms: List[float] = []
    py_latencies_ms: List[float] = []
    convergence_rows: List[Dict[str, Any]] = []
    crossover_rows: List[Dict[str, Any]] = []
    flux_leg_rows: List[Dict[str, Any]] = []
    grid_rows: List[Dict[str, Any]] = []

    for c in cases:
        cid = c["id"]
        sub = c["substrate"]
        formula_items = c["formula"]
        valid_ok, valid_errs = validate_formula(formula_items)
        ftup = to_engine_formula(formula_items)
        sched = normalize_temp_profile(temp_profile=c["temp_profile"], substrate=sub)

        eval_times = collect_case_eval_times(c)
        # Ensure pair timestamps and constant-sweep timestamps are included
        for p in pairs:
            if cid in (p["early_heat_case_id"], p["late_heat_case_id"]):
                eval_times = sorted(set(eval_times + [
                    round(float(p["early_mass_check_hours"]), 4),
                    round(float(p["late_flux_check_hours"]), 4),
                    *[round(float(t), 4) for t in p["crossover_grid_hours"]],
                ]))
        if const_sweep and cid in const_sweep["case_ids"]:
            eval_times = sorted(set(eval_times + [
                round(float(const_sweep["mass_check_hours"]), 4),
                *[round(float(t), 4) for t in const_sweep["crossover_grid_hours"]],
            ]))
        max_hr = max(eval_times)

        # Full predictions (Hybrid & Strict ML)
        preds_hyb = predict_at_times_profile(engine_hybrid, user_hybrid, ftup, eval_times, sub, temp_profile=sched)
        preds_ml = predict_at_times_profile(engine_ml, user_ml, ftup, eval_times, sub, temp_profile=sched)
        hybrid_preds_by_id[cid] = preds_hyb
        ml_preds_by_id[cid] = preds_ml

        # Pillar 1: Temperature checkpoints
        cp_ok = True
        max_temp_err = 0.0
        for cp in c.get("expected_temp_checkpoints", []):
            th = round(float(cp["t_hours"]), 4)
            exp_tc = float(cp["temp_c"])
            got_tc = float(preds_hyb[th]["temp_celsius"])
            err = abs(got_tc - exp_tc)
            max_temp_err = max(max_temp_err, err)
            if err > 0.05:
                cp_ok = False

        # Pillar 2: Conservation, Monotonicity & C vs Python Parity + Pillar 7 Latency
        ode_comps = build_ode_components(engine_hybrid.sim, ftup)
        eng_c = EscapeODEEngine()
        t0_c = time.perf_counter()
        res_c = eng_c.simulate_trajectory(
            ode_comps, substrate=sub, total_time_hours=max_hr, eval_time_hours=eval_times, temp_profile=sched
        )
        c_ms = (time.perf_counter() - t0_c) * 1000.0
        c_latencies_ms.append(c_ms)

        eng_py = EscapeODEEngine()
        with patch("v3_stage1.physics.escape_ode._get_ode_fast_lib", return_value=None):
            t0_py = time.perf_counter()
            res_py = eng_py.simulate_trajectory(
                ode_comps, substrate=sub, total_time_hours=max_hr, eval_time_hours=eval_times, temp_profile=sched
            )
            py_ms = (time.perf_counter() - t0_py) * 1000.0
        py_latencies_ms.append(py_ms)

        masses_c = [res_c["snapshots"][t]["total_surface_mass_mg"] for t in eval_times]
        non_neg = all(math.isfinite(m) and m >= 0.0 for m in masses_c)
        mono_depl = all(masses_c[i] >= masses_c[i + 1] - 1e-8 for i in range(len(masses_c) - 1))
        max_mass_diff = 0.0
        max_flux_diff = 0.0
        for t in eval_times:
            sc = res_c["snapshots"][t]
            sp = res_py["snapshots"][t]
            max_mass_diff = max(max_mass_diff, abs(sc["total_surface_mass_mg"] - sp["total_surface_mass_mg"]))
            max_flux_diff = max(max_flux_diff, abs(sc["total_headspace_emission_ug_s"] - sp["total_headspace_emission_ug_s"]))
            for comp_name in sc["components"]:
                max_mass_diff = max(
                    max_mass_diff,
                    abs(sc["components"][comp_name]["mass_remaining_mg"] - sp["components"][comp_name]["mass_remaining_mg"]),
                )
                max_flux_diff = max(
                    max_flux_diff,
                    abs(sc["components"][comp_name]["emission_rate_ug_s"] - sp["components"][comp_name]["emission_rate_ug_s"]),
                )
        c_py_parity_ok = (max_mass_diff < 1e-9) and (max_flux_diff < 1e-9)

        # Pillar 3: Dual-Reference Discretization Convergence
        #   (a) Isolated dT chunking (dt=10s, dT=0.25 vs dt=10s, dT=0.05)
        #   (b) Combined Euler + chunking (dt=10s, dT=0.25 vs dt=2s, dT=0.05)
        if c.get("convergence_probe"):
            res_dt_fine = EscapeODEEngine().simulate_trajectory(
                ode_comps,
                substrate=sub,
                total_time_hours=max_hr,
                eval_time_hours=eval_times,
                dt_seconds=10.0,
                temp_profile=sched,
                max_temp_delta_c=0.05,
            )
            res_fine = EscapeODEEngine().simulate_trajectory(
                ode_comps,
                substrate=sub,
                total_time_hours=max_hr,
                eval_time_hours=eval_times,
                dt_seconds=2.0,
                temp_profile=sched,
                max_temp_delta_c=0.05,
            )
            dt_max_rel_m, dt_mean_rel_m, dt_max_log_f = compute_discretization_diff(res_c, res_dt_fine, eval_times)
            max_rel_m, mean_rel_m, max_log_f = compute_discretization_diff(res_c, res_fine, eval_times)
            chunk_ok = (dt_max_rel_m < 1.0) and (dt_max_log_f < 0.02)
            comb_ok = (max_rel_m < 3.0) and (max_log_f < 0.10)
            convergence_rows.append({
                "id": cid,
                "category": c["category"],
                "dt_only_max_rel_mass_err_pct": round(dt_max_rel_m, 4),
                "dt_only_mean_rel_mass_err_pct": round(dt_mean_rel_m, 4),
                "dt_only_max_abs_log10_flux_diff": round(dt_max_log_f, 4),
                "chunk_passed": bool(chunk_ok),
                "max_rel_mass_err_pct": round(max_rel_m, 4),
                "mean_rel_mass_err_pct": round(mean_rel_m, 4),
                "max_abs_log10_flux_diff": round(max_log_f, 4),
                "combined_passed": bool(comb_ok),
                "passed": bool(chunk_ok and comb_ok),
            })

        # Pillar 4: Thermodynamic Isothermal Sandwich Bounds
        sandwich_times = [round(float(t), 4) for t in c.get("sandwich_eval_hours", [])]
        sandwich_ok = True
        strict_interior_hits = 0
        strict_interior_eligible = 0
        if not sched.is_constant and sandwich_times:
            t_min_c, t_max_c, _ = sample_temp_bounds(sched, max(sandwich_times))
            res_tmin = EscapeODEEngine().simulate_trajectory(
                ode_comps, substrate=sub, total_time_hours=max(sandwich_times), eval_time_hours=sandwich_times, temp_celsius=t_min_c
            )
            res_tmax = EscapeODEEngine().simulate_trajectory(
                ode_comps, substrate=sub, total_time_hours=max(sandwich_times), eval_time_hours=sandwich_times, temp_celsius=t_max_c
            )
            for t in sandwich_times:
                m_dyn = float(res_c["snapshots"][t]["total_surface_mass_mg"])
                m_lo = float(res_tmax["snapshots"][t]["total_surface_mass_mg"])
                m_hi = float(res_tmin["snapshots"][t]["total_surface_mass_mg"])
                if not (m_lo - 1e-6 <= m_dyn <= m_hi + 1e-6):
                    sandwich_ok = False
                if (m_hi - m_lo) > 1e-4:
                    strict_interior_eligible += 1
                    if m_lo + 1e-5 < m_dyn < m_hi - 1e-5:
                        strict_interior_hits += 1

        # Pillar 4b: Crossover Sandwich Bounds
        if "crossover_check" in c:
            cc = c["crossover_check"]
            c_grid = [round(float(t), 4) for t in cc["grid_hours"]]
            t_min_c, t_max_c, _ = sample_temp_bounds(sched, max(c_grid))
            p_tmin = predict_at_times_profile(engine_hybrid, user_hybrid, ftup, c_grid, sub, temp_celsius=t_min_c)
            p_tmax = predict_at_times_profile(engine_hybrid, user_hybrid, ftup, c_grid, sub, temp_celsius=t_max_c)
            tc_dyn = find_crossover_time(preds_hyb, c_grid, cc["phase_a"], cc["phase_b"])
            tc_lo = find_crossover_time(p_tmax, c_grid, cc["phase_a"], cc["phase_b"])
            tc_hi = find_crossover_time(p_tmin, c_grid, cc["phase_a"], cc["phase_b"])
            lo_ok = (tc_dyn is not None) and ((tc_lo is None) or (tc_lo - 1e-6 <= tc_dyn))
            if tc_hi is not None:
                hi_ok = (tc_dyn is not None) and (tc_dyn <= tc_hi + 1e-6)
            else:
                first_dom_tmin = norm_mol_name(p_tmin[c_grid[0]]["dominant_component"])
                hi_ok = (first_dom_tmin == norm_mol_name(cc["phase_a"]))
            cross_ok = (tc_dyn is not None) and lo_ok and hi_ok
            crossover_rows.append({
                "id": cid,
                "t_min_c": round(t_min_c, 1),
                "t_max_c": round(t_max_c, 1),
                "t_cross_tmax_h": tc_lo,
                "t_cross_dyn_h": tc_dyn,
                "t_cross_tmin_h": tc_hi,
                "grid_max_h": round(max(c_grid), 2),
                "passed": bool(cross_ok),
            })

        # Pillar 5: Dynamic Thermal Phenomena (flux legs, warming depletion, cooling preservation, controls)
        for leg in c.get("flux_legs", []):
            ta = round(float(leg["t_a"]), 4)
            tb = round(float(leg["t_b"]), 4)
            tgt = leg["target"]
            if tgt == "total":
                fa = preds_hyb[ta]["total_headspace_emission_ug_s"]
                fb = preds_hyb[tb]["total_headspace_emission_ug_s"]
            else:
                fa = preds_hyb[ta]["component_physical_states"][tgt]["emission_rate_ug_s"]
                fb = preds_hyb[tb]["component_physical_states"][tgt]["emission_rate_ug_s"]
            dir_ok = (fb > fa) if leg["dir"] == "up" else (fb < fa)
            inten_ok = True
            if leg.get("expect_intensity_bloom"):
                inten_ok = preds_hyb[tb]["intensity_pct"] > preds_hyb[ta]["intensity_pct"]
            flux_leg_rows.append({
                "id": cid,
                "t_a": ta,
                "t_b": tb,
                "dir": leg["dir"],
                "target": tgt,
                "flux_a": round(fa, 6),
                "flux_b": round(fb, 6),
                "ratio": round(fb / max(1e-12, fa), 3),
                "intensity_a": preds_hyb[ta]["intensity_pct"],
                "intensity_b": preds_hyb[tb]["intensity_pct"],
                "passed": bool(dir_ok and inten_ok),
            })

        warm_depl_ok = None
        if "warming_depletion_check" in c:
            wd = c["warming_depletion_check"]
            tw = round(float(wd["t_hours"]), 4)
            base_c = float(wd["baseline_temp_c"])
            r_base = EscapeODEEngine().simulate_trajectory(
                ode_comps, substrate=sub, total_time_hours=tw, eval_time_hours=[tw], temp_celsius=base_c
            )
            warm_depl_ok = float(res_c["snapshots"][tw]["total_surface_mass_mg"]) < float(r_base["snapshots"][tw]["total_surface_mass_mg"])

        cool_pres_ok = None
        if "cooling_preservation_check" in c:
            cp_chk = c["cooling_preservation_check"]
            tc_h = round(float(cp_chk["t_hours"]), 4)
            base_c = float(cp_chk["baseline_temp_c"])
            r_base = EscapeODEEngine().simulate_trajectory(
                ode_comps, substrate=sub, total_time_hours=tc_h, eval_time_hours=[tc_h], temp_celsius=base_c
            )
            cool_pres_ok = float(res_c["snapshots"][tc_h]["total_surface_mass_mg"]) > float(r_base["snapshots"][tc_h]["total_surface_mass_mg"])

        # Controls (scalar equivalence for default/constant/flat-ramp, minute-ramp parity, non-odorant)
        scalar_eq_ok = None
        if "equivalence_scalar_temp_c" in c:
            sc_temp = float(c["equivalence_scalar_temp_c"])
            r_sc = EscapeODEEngine().simulate_trajectory(
                ode_comps, substrate=sub, total_time_hours=max_hr, eval_time_hours=eval_times, temp_celsius=sc_temp
            )
            max_eq_diff = max(
                abs(res_c["snapshots"][t]["total_surface_mass_mg"] - r_sc["snapshots"][t]["total_surface_mass_mg"])
                for t in eval_times
            )
            default_match = True
            if c["temp_profile"].get("mode") == "default":
                default_sched = normalize_temp_profile(temp_profile=None, substrate=sub)
                default_match = abs(default_sched.constant_temp_c - sc_temp) < 1e-6
            scalar_eq_ok = bool(sched.is_constant and default_match and max_eq_diff < 1e-10)

        minute_parity_ok = None
        if "parity_with_hours_ramp" in c:
            sched_hr = normalize_temp_profile(temp_profile=c["parity_with_hours_ramp"], substrate=sub)
            r_hr = EscapeODEEngine().simulate_trajectory(
                ode_comps, substrate=sub, total_time_hours=max_hr, eval_time_hours=eval_times, temp_profile=sched_hr
            )
            max_min_diff = max(
                abs(res_c["snapshots"][t]["total_surface_mass_mg"] - r_hr["snapshots"][t]["total_surface_mass_mg"])
                for t in eval_times
            )
            minute_parity_ok = bool(max_min_diff < 1e-10)

        non_odor_ok = None
        if c.get("is_non_odorant_control"):
            non_odor_ok = all(
                preds_hyb[t]["dominant_component"] == "None (Sub-threshold)" and len(preds_hyb[t]["active_tags"]) == 0
                for t in eval_times
            )

        # Pillar 6: Dynamic Time Grid & Semantic Phase Accuracy (Top-1 + Broad Conformal, Hybrid vs Strict ML)
        if not sched.is_constant and not c.get("is_non_odorant_control"):
            dyn_grid, axis_max_h = engine_hybrid.compute_dynamic_time_grid(
                ftup, substrate=sub, temp_profile=sched
            )
            interior_crits = [tc for tc in sched.critical_times_hours() if 0.0 < tc < axis_max_h - 1e-4]
            exact_hits = sum(
                1 for tc in interior_crits if any(abs(gt - tc) <= 0.05 for gt in dyn_grid)
            )
            norm_hits = sum(
                1
                for tc in interior_crits
                if any(abs((gt / axis_max_h) ** 0.45 - (tc / axis_max_h) ** 0.45) <= 0.06 for gt in dyn_grid)
            )
            grid_ok = (axis_max_h >= 0.75) and (dyn_grid == sorted(set(dyn_grid))) and (len(dyn_grid) >= 2)
            grid_rows.append({
                "id": cid,
                "axis_max_h": round(axis_max_h, 2),
                "grid_len": len(dyn_grid),
                "interior_crits": len(interior_crits),
                "exact_hits": exact_hits,
                "norm_hits": norm_hits,
                "passed": grid_ok,
            })

        sem_hyb_top1 = 0
        sem_ml_top1 = 0
        sem_hyb_hits = 0
        sem_ml_hits = 0
        sem_total = len(c.get("expected_semantic_phases", []))
        for ph in c.get("expected_semantic_phases", []):
            th = round(float(ph["t_hours"]), 4)
            h_top1, h_conf = match_broad(
                preds_hyb[th]["smell_name"], preds_hyb[th]["active_tags"], ph["broad"], preds_hyb[th]["coarse_parents"]
            )
            m_top1, m_conf = match_broad(
                preds_ml[th]["smell_name"], preds_ml[th]["active_tags"], ph["broad"], preds_ml[th]["coarse_parents"]
            )
            sem_hyb_top1 += int(h_top1)
            sem_ml_top1 += int(m_top1)
            sem_hyb_hits += int(h_conf)
            sem_ml_hits += int(m_conf)

        case_reports[cid] = {
            "id": cid,
            "category": c["category"],
            "title": c["title"],
            "substrate": sub,
            "schedule_mode": sched.mode,
            "is_constant_schedule": bool(sched.is_constant),
            "valid_formula": valid_ok,
            "validation_errors": valid_errs,
            "temp_checkpoint_ok": cp_ok,
            "max_temp_err_c": round(max_temp_err, 4),
            "mass_non_negative": non_neg,
            "mass_monotonic": mono_depl,
            "c_py_parity_ok": c_py_parity_ok,
            "max_mass_diff_mg": max_mass_diff,
            "max_flux_diff_ug_s": max_flux_diff,
            "sandwich_ok": sandwich_ok,
            "strict_interior_hits": strict_interior_hits,
            "strict_interior_eligible": strict_interior_eligible,
            "warming_depletion_ok": warm_depl_ok,
            "cooling_preservation_ok": cool_pres_ok,
            "scalar_equivalence_ok": scalar_eq_ok,
            "minute_parity_ok": minute_parity_ok,
            "non_odorant_control_ok": non_odor_ok,
            "sem_total": sem_total,
            "sem_hybrid_top1_hits": sem_hyb_top1,
            "sem_ml_top1_hits": sem_ml_top1,
            "sem_hybrid_hits": sem_hyb_hits,
            "sem_ml_hits": sem_ml_hits,
            "c_latency_ms": round(c_ms, 2),
            "py_latency_ms": round(py_ms, 2),
        }

    # -------------------------------------------------------------------------
    # Pillar 5b: Paired Path-Dependence Controls
    # -------------------------------------------------------------------------
    pair_rows = []
    for p in pairs:
        e_id = p["early_heat_case_id"]
        l_id = p["late_heat_case_id"]
        e_case = next(x for x in cases if x["id"] == e_id)
        l_case = next(x for x in cases if x["id"] == l_id)
        sched_e = normalize_temp_profile(temp_profile=e_case["temp_profile"], substrate=e_case["substrate"])
        sched_l = normalize_temp_profile(temp_profile=l_case["temp_profile"], substrate=l_case["substrate"])
        _, _, mean_e = sample_temp_bounds(sched_e, float(p["window_end_hours"]))
        _, _, mean_l = sample_temp_bounds(sched_l, float(p["window_end_hours"]))
        mean_match = (abs(mean_e - p["expected_mean_temp_c"]) < 0.05) and (abs(mean_l - p["expected_mean_temp_c"]) < 0.05)

        t_mass = round(float(p["early_mass_check_hours"]), 4)
        vol = p["volatile_component"]
        m_vol_e = hybrid_preds_by_id[e_id][t_mass]["component_physical_states"][vol]["mass_remaining_mg"]
        m_vol_l = hybrid_preds_by_id[l_id][t_mass]["component_physical_states"][vol]["mass_remaining_mg"]
        early_depl_ok = m_vol_e < m_vol_l

        c_grid = [round(float(t), 4) for t in p["crossover_grid_hours"]]
        tc_e = find_crossover_time(hybrid_preds_by_id[e_id], c_grid, p["phase_a"], p["phase_b"])
        tc_l = find_crossover_time(hybrid_preds_by_id[l_id], c_grid, p["phase_a"], p["phase_b"])
        cross_order_ok = (tc_e is not None) and (tc_l is not None) and (tc_e < tc_l)

        t_late = round(float(p["late_flux_check_hours"]), 4)
        f_late_e = hybrid_preds_by_id[e_id][t_late]["total_headspace_emission_ug_s"]
        f_late_l = hybrid_preds_by_id[l_id][t_late]["total_headspace_emission_ug_s"]
        late_flux_ok = f_late_l > f_late_e

        pair_rows.append({
            "pair_id": p["pair_id"],
            "title": p["title"],
            "mean_temp_early_c": round(mean_e, 2),
            "mean_temp_late_c": round(mean_l, 2),
            "mean_match": mean_match,
            "vol_mass_early_mg": round(m_vol_e, 4),
            "vol_mass_late_mg": round(m_vol_l, 4),
            "early_depl_ok": early_depl_ok,
            "t_cross_early_h": tc_e,
            "t_cross_late_h": tc_l,
            "cross_order_ok": cross_order_ok,
            "late_flux_early_ug_s": round(f_late_e, 5),
            "late_flux_late_ug_s": round(f_late_l, 5),
            "late_flux_ok": late_flux_ok,
            "passed": bool(mean_match and early_depl_ok and cross_order_ok and late_flux_ok),
        })

    # -------------------------------------------------------------------------
    # Pillar 5c: Explicit Constant-Temperature Sweep Control
    # -------------------------------------------------------------------------
    constant_sweep_result: Optional[Dict[str, Any]] = None
    if const_sweep:
        sweep_rows = []
        t_mass_chk = round(float(const_sweep["mass_check_hours"]), 4)
        c_grid = [round(float(t), 4) for t in const_sweep["crossover_grid_hours"]]
        for cid in const_sweep["case_ids"]:
            preds_c = hybrid_preds_by_id[cid]
            tc = find_crossover_time(preds_c, c_grid, const_sweep["phase_a"], const_sweep["phase_b"])
            sweep_rows.append({
                "id": cid,
                "temp_c": float(preds_c[0.0]["temp_celsius"]),
                "flux_0h_ug_s": round(float(preds_c[0.0]["total_headspace_emission_ug_s"]), 4),
                "mass_2h_mg": round(float(preds_c[t_mass_chk]["total_surface_mass_mg"]), 4),
                "t_cross_h": tc,
            })
        flux_inc = all(sweep_rows[i]["flux_0h_ug_s"] < sweep_rows[i + 1]["flux_0h_ug_s"] for i in range(len(sweep_rows) - 1))
        mass_dec = all(sweep_rows[i]["mass_2h_mg"] > sweep_rows[i + 1]["mass_2h_mg"] for i in range(len(sweep_rows) - 1))
        tcs = [r["t_cross_h"] for r in sweep_rows]
        tc_valid = all(x is not None for x in tcs)
        tc_mono = tc_valid and all(tcs[i] >= tcs[i + 1] for i in range(len(tcs) - 1))
        tc_fast = tc_valid and (tcs[0] > tcs[-1])
        constant_sweep_result = {
            "title": const_sweep["title"],
            "flux_strict_increasing": flux_inc,
            "mass_strict_decreasing": mass_dec,
            "crossover_monotonic_noninc": tc_mono,
            "crossover_strict_accelerated": tc_fast,
            "passed": bool(flux_inc and mass_dec and tc_mono and tc_fast),
            "rows": sweep_rows,
        }

    # -------------------------------------------------------------------------
    # Pillar 8: External Physical Ground Truth (NIST Antoine Along Ramps)
    # -------------------------------------------------------------------------
    nist_antoine_result = evaluate_nist_antoine_ramps(engine_hybrid.sim)

    # -------------------------------------------------------------------------
    # Aggregate Metrics & Scorecard
    # -------------------------------------------------------------------------
    n_cases = len(cases)
    valid_n = sum(1 for r in case_reports.values() if r["valid_formula"])
    cp_n = sum(1 for r in case_reports.values() if r["temp_checkpoint_ok"])
    inv_n = sum(1 for r in invalid_results if r["rejected"])
    mass_ok_n = sum(1 for r in case_reports.values() if r["mass_non_negative"] and r["mass_monotonic"])
    parity_n = sum(1 for r in case_reports.values() if r["c_py_parity_ok"])
    max_parity_mass_diff = max(r["max_mass_diff_mg"] for r in case_reports.values())
    max_parity_flux_diff = max(r["max_flux_diff_ug_s"] for r in case_reports.values())

    non_const_reports = [r for r in case_reports.values() if not r["is_constant_schedule"]]
    sandwich_n = sum(1 for r in non_const_reports if r["sandwich_ok"])
    strict_int_hits = sum(r["strict_interior_hits"] for r in non_const_reports)
    strict_int_tot = sum(r["strict_interior_eligible"] for r in non_const_reports)

    chunk_conv_n = sum(1 for r in convergence_rows if r["chunk_passed"])
    comb_conv_n = sum(1 for r in convergence_rows if r["combined_passed"])
    conv_n = sum(1 for r in convergence_rows if r["passed"])
    cross_n = sum(1 for r in crossover_rows if r["passed"])
    leg_n = sum(1 for r in flux_leg_rows if r["passed"])
    warm_checks = [r["warming_depletion_ok"] for r in case_reports.values() if r["warming_depletion_ok"] is not None]
    cool_checks = [r["cooling_preservation_ok"] for r in case_reports.values() if r["cooling_preservation_ok"] is not None]
    pair_n = sum(1 for r in pair_rows if r["passed"])
    scalar_eq_checks = [r["scalar_equivalence_ok"] for r in case_reports.values() if r["scalar_equivalence_ok"] is not None]
    minute_checks = [r["minute_parity_ok"] for r in case_reports.values() if r["minute_parity_ok"] is not None]
    non_odor_ctrl_ok = case_reports["suite7_case_25"]["non_odorant_control_ok"]
    const_sweep_ok = bool(constant_sweep_result and constant_sweep_result["passed"])

    grid_valid_n = sum(1 for r in grid_rows if r["passed"])
    tot_crits = sum(r["interior_crits"] for r in grid_rows)
    exact_crit_hits = sum(r["exact_hits"] for r in grid_rows)
    norm_crit_hits = sum(r["norm_hits"] for r in grid_rows)

    sem_tot = sum(r["sem_total"] for r in case_reports.values())
    sem_hyb_top1 = sum(r["sem_hybrid_top1_hits"] for r in case_reports.values())
    sem_ml_top1 = sum(r["sem_ml_top1_hits"] for r in case_reports.values())
    sem_hyb = sum(r["sem_hybrid_hits"] for r in case_reports.values())
    sem_ml = sum(r["sem_ml_hits"] for r in case_reports.values())

    category_summary: List[Dict[str, Any]] = []
    seen_cats: List[str] = []
    for c in cases:
        if c["category"] not in seen_cats:
            seen_cats.append(c["category"])
    for cat in seen_cats:
        cat_reps = [r for r in case_reports.values() if r["category"] == cat]
        modes = sorted(set(r["schedule_mode"] for r in cat_reps))
        subs = sorted(set(r["substrate"] for r in cat_reps))
        category_summary.append({
            "category": cat,
            "count": len(cat_reps),
            "modes": modes,
            "substrates": subs,
            "checkpoints_ok": f"{sum(1 for r in cat_reps if r['temp_checkpoint_ok'])}/{len(cat_reps)}",
            "parity_ok": f"{sum(1 for r in cat_reps if r['c_py_parity_ok'])}/{len(cat_reps)}",
        })

    c_mean_ms = float(np.mean(c_latencies_ms))
    c_p95_ms = float(np.percentile(c_latencies_ms, 95))
    py_mean_ms = float(np.mean(py_latencies_ms))
    py_p95_ms = float(np.percentile(py_latencies_ms, 95))
    speedup = py_mean_ms / max(1e-6, c_mean_ms)

    elapsed = time.time() - t_bench_start

    summary = {
        "runtime_sec": round(elapsed, 2),
        "total_cases": n_cases,
        "categories": len(category_summary),
        "formula_validity": f"{valid_n}/{n_cases}",
        "temp_checkpoint_accuracy": f"{cp_n}/{n_cases}",
        "invalid_profile_rejections": f"{inv_n}/{len(invalid_results)}",
        "mass_conservation_and_monotonicity": f"{mass_ok_n}/{n_cases}",
        "c_vs_python_parity": f"{parity_n}/{n_cases}",
        "max_parity_mass_diff_mg": max_parity_mass_diff,
        "max_parity_flux_diff_ug_s": max_parity_flux_diff,
        "temp_chunk_convergence": f"{chunk_conv_n}/{len(convergence_rows)}",
        "combined_discretization_convergence": f"{comb_conv_n}/{len(convergence_rows)}",
        "discretization_convergence": f"{conv_n}/{len(convergence_rows)}",
        "isothermal_sandwich_bounds": f"{sandwich_n}/{len(non_const_reports)}",
        "strict_interior_sandwich_points": f"{strict_int_hits}/{strict_int_tot}",
        "crossover_sandwich_bounds": f"{cross_n}/{len(crossover_rows)}",
        "dynamic_flux_legs": f"{leg_n}/{len(flux_leg_rows)}",
        "warming_depletion_checks": f"{sum(warm_checks)}/{len(warm_checks)}",
        "cooling_preservation_checks": f"{sum(cool_checks)}/{len(cool_checks)}",
        "path_dependence_pairs": f"{pair_n}/{len(pair_rows)}",
        "scalar_equivalence_checks": f"{sum(scalar_eq_checks)}/{len(scalar_eq_checks)}",
        "minute_ramp_parity": all(minute_checks) if minute_checks else False,
        "constant_temp_sweep_passed": const_sweep_ok,
        "non_odorant_thermal_control": bool(non_odor_ctrl_ok),
        "dynamic_grid_validity": f"{grid_valid_n}/{len(grid_rows)}",
        "dynamic_grid_critical_point_exact": f"{exact_crit_hits}/{tot_crits}",
        "dynamic_grid_critical_point_norm": f"{norm_crit_hits}/{tot_crits}",
        "semantic_top1_hybrid": f"{sem_hyb_top1}/{sem_tot} ({sem_hyb_top1/max(1,sem_tot)*100:.1f}%)",
        "semantic_top1_strict_ml": f"{sem_ml_top1}/{sem_tot} ({sem_ml_top1/max(1,sem_tot)*100:.1f}%)",
        "semantic_broad_hybrid": f"{sem_hyb}/{sem_tot} ({sem_hyb/max(1,sem_tot)*100:.1f}%)",
        "semantic_broad_strict_ml": f"{sem_ml}/{sem_tot} ({sem_ml/max(1,sem_tot)*100:.1f}%)",
        "nist_antoine_ramp_mae_15_45_log10_mmhg": nist_antoine_result["mae_15_45_log10_mmhg"],
        "nist_antoine_extreme_mae_m5_65_log10_mmhg": nist_antoine_result["mae_extreme_m5_65_log10_mmhg"],
        "c_segment_mean_ms": round(c_mean_ms, 2),
        "c_segment_p95_ms": round(c_p95_ms, 2),
        "py_fallback_mean_ms": round(py_mean_ms, 2),
        "py_fallback_p95_ms": round(py_p95_ms, 2),
        "c_vs_py_speedup": round(speedup, 2),
    }

    BENCH7_OUT_JSON.write_text(
        json.dumps(
            {
                "summary": summary,
                "category_coverage": category_summary,
                "invalid_results": invalid_results,
                "cases": list(case_reports.values()),
                "convergence": convergence_rows,
                "crossovers": crossover_rows,
                "flux_legs": flux_leg_rows,
                "path_dependence_pairs": pair_rows,
                "constant_temp_sweep": constant_sweep_result,
                "nist_antoine_validation": nist_antoine_result,
                "dynamic_grids": grid_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Generate Markdown Report
    md: List[str] = []
    md.append("# AuraSense Benchmark Report: Suite 7 (Full Environment Temperature Mode & Interpolation Suite)")
    md.append("")
    md.append(
        f"- **Runtime:** {elapsed:.2f}s (CPU, All {n_cases} `bench7.json` Cases across {len(category_summary)} Categories + {len(pair_rows)} Path-Dependence Pairs + 1 Constant Sweep + {len(invalid_results)} Invalid Rejections — Zero Cherry-Picking)"
    )
    md.append(
        "- **Scope Beyond Suite 6:** Benchmarks all temperature schedule modes (`default`, explicit `constant`, 2-point `ramp`, multi-point `keyframes`, minute-based inputs, unsorted keyframes, step discontinuities), scalar/minute equivalence, C-vs-Python parity, chunk/Euler convergence, thermodynamic sandwich bounds, equal-mean path dependence, dynamic grid capture, NIST Antoine ramp MAE, and honest Top-1 Single-Scent vs. Broad Conformal semantics."
    )
    md.append("")
    md.append("## 1. Executive Scorecard")
    md.append("")
    md.append("| Pillar | Metric | Result |")
    md.append("| :--- | :--- | ---: |")
    md.append(f"| 1. Validity & Schedule Math | Formula + SMILES Validity | **{valid_n}/{n_cases}** |")
    md.append(f"| 1. Validity & Schedule Math | Piecewise-Linear & Mode Checkpoint Accuracy (`<= 0.05 °C`) | **{cp_n}/{n_cases}** |")
    md.append(f"| 1. Validity & Schedule Math | Invalid Schedule Rejections (`ValueError`) | **{inv_n}/{len(invalid_results)}** |")
    md.append(f"| 2. Numerical Integrity | Mass Conservation & Monotonic Depletion | **{mass_ok_n}/{n_cases}** |")
    md.append(f"| 2. Numerical Integrity | C `run_ode_segment` vs Python Parity (`< 1e-9`) | **{parity_n}/{n_cases}** (max `Δm={max_parity_mass_diff:.2e}`, `Δf={max_parity_flux_diff:.2e}`) |")
    md.append(f"| 3. Discretization Convergence | Isolated `ΔT` Chunking (`dt=10s`, `0.25°C` vs `0.05°C`) | **{chunk_conv_n}/{len(convergence_rows)}** (`<1%` mass, `<0.02` log10 flux) |")
    md.append(f"| 3. Discretization Convergence | Combined Euler+Chunk (`dt=10s,0.25°C` vs `2s,0.05°C`) | **{comb_conv_n}/{len(convergence_rows)}** (`<3%` mass, `<0.10` log10 flux) |")
    md.append(f"| 4. Thermodynamic Bounds | Isothermal Sandwich `M(T_max) <= M(T(t)) <= M(T_min)` | **{sandwich_n}/{len(non_const_reports)}** (strict interior `{strict_int_hits}/{strict_int_tot}`) |")
    md.append(f"| 4. Thermodynamic Bounds | Crossover Time Sandwich `t_c(T_max) <= t_c(T(t)) <= t_c(T_min)` | **{cross_n}/{len(crossover_rows)}** |")
    md.append(f"| 5. Dynamic Phenomena | Warming Re-Bloom / Cooling / Reversible Flux Legs | **{leg_n}/{len(flux_leg_rows)}** |")
    md.append(f"| 5. Dynamic Phenomena | Warming Depletion (`M_warm < M_cold`) & Cooling Preservation (`M_cool > M_hot`) | **{sum(warm_checks)}/{len(warm_checks)}** & **{sum(cool_checks)}/{len(cool_checks)}** |")
    md.append(f"| 5. Dynamic Phenomena | Paired Path-Dependence Controls (Equal 30°C Mean) | **{pair_n}/{len(pair_rows)}** |")
    md.append(f"| 5. Controls & Modes | Default / Constant / Flat Scalar Equivalence (`< 1e-10`) & Minute Parity | **{sum(scalar_eq_checks)}/{len(scalar_eq_checks)}** & **{'✓' if all(minute_checks) else '✗'}** |")
    md.append(f"| 5. Controls & Modes | Constant-Temp Sweep (15/25/37/45°C Mono) & Non-Odorant Control | **{'✓' if const_sweep_ok else '✗'}** & **{'✓' if non_odor_ctrl_ok else '✗'}** |")
    md.append(f"| 6. Stage 2/3 Semantics | Dynamic Grid Validity / Critical Point Coverage (`norm <= 0.06`) | **{grid_valid_n}/{len(grid_rows)}** / **{norm_crit_hits}/{tot_crits}** (exact `<=0.05h`: `{exact_crit_hits}/{tot_crits}`) |")
    md.append(f"| 6. Stage 2/3 Semantics | **Top-1 Single-Scent Accuracy** (Hybrid / Strict ML) | **{sem_hyb_top1}/{sem_tot} ({sem_hyb_top1/max(1,sem_tot)*100:.1f}%)** / **{sem_ml_top1}/{sem_tot} ({sem_ml_top1/max(1,sem_tot)*100:.1f}%)** |")
    md.append(f"| 6. Stage 2/3 Semantics | Broad Conformal Accuracy (Hybrid / Strict ML) | **{sem_hyb}/{sem_tot} ({sem_hyb/max(1,sem_tot)*100:.1f}%)** / **{sem_ml}/{sem_tot} ({sem_ml/max(1,sem_tot)*100:.1f}%)** |")
    md.append(f"| 7. Runtime Latency | C `run_ode_segment` vs Python Fallback Mean (Speedup) | **{c_mean_ms:.2f} ms** vs **{py_mean_ms:.2f} ms** (**{speedup:.1f}×**) |")
    md.append(f"| 8. External Ground Truth | NIST Antoine Ramp MAE (`15↔45°C` / `-5→65°C` extreme) | **{nist_antoine_result['mae_15_45_log10_mmhg']:.3f}** / **{nist_antoine_result['mae_extreme_m5_65_log10_mmhg']:.3f}** log10 mmHg |")
    md.append("")

    md.append("## 1b. Mode & Category Coverage (35 Cases across 9 Categories)")
    md.append("")
    md.append("| Category | Cases | Temperature Modes | Substrates | `ΔT` Checkpoints | `C/Py` Parity |")
    md.append("| :--- | ---: | :--- | :--- | :---: | :---: |")
    for cs in category_summary:
        md.append(
            f"| `{cs['category']}` | {cs['count']} | {', '.join(f'`{m}`' for m in cs['modes'])} | {', '.join(cs['substrates'])} | {cs['checkpoints_ok']} | {cs['parity_ok']} |"
        )
    md.append("")

    md.append("## 2. ODE Discretization Convergence (Isolated `ΔT` Chunking & Combined `dt + ΔT`)")
    md.append("")
    md.append("| Case | Category | `ΔT`-Only Max Mass Err | `ΔT`-Only `|Δ log10 Flux|` | Combined Max Mass Err | Combined `|Δ log10 Flux|` | Chunk | Comb |")
    md.append("| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: |")
    for r in convergence_rows:
        md.append(
            f"| {r['id']} | {r['category']} | {r['dt_only_max_rel_mass_err_pct']:.3f}% | {r['dt_only_max_abs_log10_flux_diff']:.4f} | {r['max_rel_mass_err_pct']:.3f}% | {r['max_abs_log10_flux_diff']:.4f} | {'✓' if r['chunk_passed'] else '✗'} | {'✓' if r['combined_passed'] else '✗'} |"
        )
    md.append("")

    md.append("## 3. Crossover Timing Sandwich Under Dynamic Temperature")
    md.append("")
    md.append("| Case | `T_min` | `T_max` | `t_cross(T_max)` | `t_cross(T(t))` | `t_cross(T_min)` | Pass |")
    md.append("| :--- | ---: | ---: | ---: | ---: | ---: | :---: |")
    def _fmt_tc(val: Optional[float], gmax: float) -> str:
        return f">{gmax}h" if val is None else f"{val}h"

    for r in crossover_rows:
        gmax = r["grid_max_h"]
        md.append(
            f"| {r['id']} | {r['t_min_c']}°C | {r['t_max_c']}°C | {_fmt_tc(r['t_cross_tmax_h'], gmax)} | {_fmt_tc(r['t_cross_dyn_h'], gmax)} | {_fmt_tc(r['t_cross_tmin_h'], gmax)} | {'✓' if r['passed'] else '✗'} |"
        )
    md.append("")

    md.append("## 4. Paired Path-Dependence Controls (Identical Integral Mean Temperature = 30.0°C)")
    md.append("")
    md.append("| Pair | Mean T (Early / Late) | Volatile Mass Early vs Late | `t_cross` (Early vs Late) | Late-Window Flux (Early vs Late) | Pass |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in pair_rows:
        md.append(
            f"| {r['pair_id']} | {r['mean_temp_early_c']}°C / {r['mean_temp_late_c']}°C | {r['vol_mass_early_mg']:.4f} vs {r['vol_mass_late_mg']:.4f} mg | {r['t_cross_early_h']}h vs {r['t_cross_late_h']}h | {r['late_flux_early_ug_s']:.4f} vs {r['late_flux_late_ug_s']:.4f} µg/s | {'✓' if r['passed'] else '✗'} |"
        )
    md.append("")

    md.append("## 5. Dynamic Thermal Flux & Bloom Legs")
    md.append("")
    md.append("| Case | Window | Dir | Target | Flux `t_a` → `t_b` (µg/s) | Ratio | Pass |")
    md.append("| :--- | :--- | :---: | :--- | :--- | ---: | :---: |")
    for r in flux_leg_rows:
        md.append(
            f"| {r['id']} | {r['t_a']}h → {r['t_b']}h | `{r['dir']}` | {r['target']} | {r['flux_a']:.5f} → {r['flux_b']:.5f} | {r['ratio']:.2f}× | {'✓' if r['passed'] else '✗'} |"
        )
    md.append("")

    md.append("## 6. Constant-Temperature Monotonicity Sweep & NIST Antoine Ramp Validation")
    md.append("")
    if constant_sweep_result:
        md.append(f"**{constant_sweep_result['title']}** (Pass: `{'✓' if constant_sweep_result['passed'] else '✗'}`)")
        md.append("")
        md.append("| Case | Mode / Temp | 0h Flux (µg/s) | 2h Mass (mg) | `t_cross` (Lim→Lin) |")
        md.append("| :--- | ---: | ---: | ---: | ---: |")
        for sr in constant_sweep_result["rows"]:
            tc_s = ">4.0h" if sr["t_cross_h"] is None else f"{sr['t_cross_h']}h"
            md.append(f"| {sr['id']} | `{sr['temp_c']}°C` | {sr['flux_0h_ug_s']:.4f} | {sr['mass_2h_mg']:.4f} | {tc_s} |")
        md.append("")
    md.append("| Ramp Schedule | Molecule | Temp Span | MAE (`log10 mmHg`) | Max Err (`log10 mmHg`) | Samples |")
    md.append("| :--- | :--- | ---: | ---: | ---: | ---: |")
    for nr in nist_antoine_result["rows"]:
        md.append(
            f"| `{nr['ramp']}` | {nr['molecule']} | {nr['temp_range_c']}°C | {nr['mae_log10_mmhg']:.4f} | {nr['max_err_log10_mmhg']:.4f} | {nr['n_samples']} |"
        )
    md.append("")

    md.append(f"## 7. Per-Case Summary (All {n_cases} Cases)")
    md.append("")
    md.append("| Case | Category | Mode | Sub | `ΔT_chk` | `C/Py` | Sandwich | Top-1 (Hyb/ML) / Broad (Hyb/ML) | C (ms) | Py (ms) |")
    md.append("| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: |")
    for r in case_reports.values():
        sw = "const" if r["is_constant_schedule"] else ("✓" if r["sandwich_ok"] else "✗")
        sem_str = (
            "-"
            if r["sem_total"] == 0
            else f"{r['sem_hybrid_top1_hits']}/{r['sem_total']} ({r['sem_ml_top1_hits']}) vs {r['sem_hybrid_hits']}/{r['sem_total']} ({r['sem_ml_hits']})"
        )
        md.append(
            f"| {r['id']} | {r['category']} | `{r['schedule_mode']}` | {r['substrate']} | {'✓' if r['temp_checkpoint_ok'] else '✗'} | {'✓' if r['c_py_parity_ok'] else '✗'} | {sw} | {sem_str} | {r['c_latency_ms']:.2f} | {r['py_latency_ms']:.2f} |"
        )
    md.append("")
    md.append(f"**Cold-Cache C Latency:** mean `{c_mean_ms:.2f} ms`, p95 `{c_p95_ms:.2f} ms` vs **Python Fallback:** mean `{py_mean_ms:.2f} ms`, p95 `{py_p95_ms:.2f} ms` (**{speedup:.1f}× speedup**).")

    REPORT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote Suite 7 JSON to {BENCH7_OUT_JSON}")
    print(f"Wrote Suite 7 report to {REPORT_MD}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
