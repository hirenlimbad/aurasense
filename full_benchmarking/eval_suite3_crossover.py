#!/usr/bin/env python3
"""
Suite 3 v2.1 Benchmark: Curated Dual-Layer Crossover Phase Evaluation
======================================================================
Evaluates multi-component olfactory crossovers as continuous transition phases
[t_onset (30%), t_50 (50%), t_complete (70%)] on a dense 26-point log-time grid:

  Layer 1 — Physical Headspace Flux (Stage 1 emission_rate_ug_s)
  Layer 2 — Perceptual Dominance (Stage 3 occupancy_weights + OAV >= 1.0 + Semantics)

Across 4 physically grounded tiers from `bench3_v2.json`:
  Tier 1 (N=25): 20 high-contrast + 5 subtle-adjacent pairs (+ Spearman vs TGSC_A)
  Tier 2 (N=8) : Multi-component Top -> Heart -> Base fragrance pyramids
  Tier 3 (N=15): Comparative Physics Laws (Ratio, Temp, Solvent Matrix, Fixative Trapping)
  Tier 4 (N=6) : Lifespan-valid negative controls

Evaluates BOTH Self-Phase and Fixed-Clock semantics (no circular timing masking),
and produces an automated Physics-vs-Perception divergence diagnostic table.

Saves:
  - /d-drive/research work/odour/full_benchmarking/bench3_v2_results.json
  - /d-drive/research work/odour/full_benchmarking/benchmark_results_suite3_v2.md
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem
from scipy.stats import spearmanr

BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = Path(os.environ.get("AURASENSE_ROOT", str(BENCH_DIR.parent)))
WORKSPACE_ROOT = DEFAULT_ROOT

for p in [
    WORKSPACE_ROOT,
    WORKSPACE_ROOT / "v3_stage1",
    WORKSPACE_ROOT / "v3_stage2",
    WORKSPACE_ROOT / "v3_stage3",
    BENCH_DIR,
]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from v3_stage3.models.odour_thresholds import get_odor_detection_threshold
from v3_stage3.models.user_semantic_engine import UserSemanticEngine
from eval_bench1_and_bench3 import init_western_perfumer, match_broad, to_engine_formula

BENCH3_V2_PATH = BENCH_DIR / "bench3_v2.json"
OUT_JSON_PATH = BENCH_DIR / "bench3_v2_results.json"
OUT_MD_PATH = BENCH_DIR / "benchmark_results_suite3_v2.md"

DENSE_LOG_GRID: List[float] = [
    0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25,
    0.35, 0.50, 0.70, 1.0, 1.35, 1.8, 2.5, 3.5, 5.0, 7.0,
    10.0, 14.0, 20.0, 28.0, 36.0, 48.0,
]


def _interp_log_t(t0: float, y0: float, t1: float, y1: float, target: float) -> float:
    """Linearly interpolates crossing time in log10(t) space."""
    lt0 = math.log10(max(5e-3, float(t0)))
    lt1 = math.log10(max(5e-3, float(t1)))
    if abs(y1 - y0) <= 1e-12:
        return float(10.0 ** (0.5 * (lt0 + lt1)))
    frac = max(0.0, min(1.0, (target - y0) / (y1 - y0)))
    return float(10.0 ** (lt0 + frac * (lt1 - lt0)))


def extract_crossover_phase(
    times: List[float],
    val_a: List[float],
    val_b: List[float],
    active_mask: List[bool],
) -> Dict[str, Any]:
    """
    Extracts continuous crossover phase [t_onset (0.30), t_50 (0.50), t_complete (0.70)]
    for w_B(t) = val_b / (val_a + val_b) across active timestamps.
    """
    act_t: List[float] = []
    w_b: List[float] = []
    for t, a, b, act in zip(times, val_a, val_b, active_mask):
        tot = float(a) + float(b)
        if act and tot > 1e-12:
            act_t.append(float(t))
            w_b.append(float(b) / tot)

    if len(act_t) < 2:
        return {
            "flipped": False,
            "t_onset": None,
            "t_50": None,
            "t_complete": None,
            "complete_reached": False,
            "w_b_initial": round(w_b[0], 4) if w_b else None,
            "w_b_final": round(w_b[-1], 4) if w_b else None,
        }

    first_a_idx: Optional[int] = None
    cross_idx: Optional[int] = None
    for i, wb in enumerate(w_b):
        if wb < 0.50:
            if first_a_idx is None:
                first_a_idx = i
        elif first_a_idx is not None:
            cross_idx = i
            break

    if cross_idx is None or first_a_idx is None:
        return {
            "flipped": False,
            "t_onset": None,
            "t_50": None,
            "t_complete": None,
            "complete_reached": False,
            "w_b_initial": round(w_b[0], 4),
            "w_b_final": round(w_b[-1], 4),
        }

    t_50 = _interp_log_t(act_t[cross_idx - 1], w_b[cross_idx - 1], act_t[cross_idx], w_b[cross_idx], 0.50)

    t_onset = max(5e-3, act_t[first_a_idx])
    for j in range(cross_idx, first_a_idx, -1):
        if w_b[j - 1] < 0.30 <= w_b[j]:
            t_onset = _interp_log_t(act_t[j - 1], w_b[j - 1], act_t[j], w_b[j], 0.30)
            break
    if t_onset > t_50:
        t_onset = min(t_50, max(5e-3, act_t[cross_idx - 1]))

    t_complete = act_t[-1]
    complete_reached = False
    for k in range(max(1, cross_idx), len(act_t)):
        if w_b[k - 1] < 0.70 <= w_b[k]:
            t_complete = _interp_log_t(act_t[k - 1], w_b[k - 1], act_t[k], w_b[k], 0.70)
            complete_reached = True
            break
    if t_complete < t_50:
        t_complete = t_50

    return {
        "flipped": True,
        "t_onset": round(float(t_onset), 4),
        "t_50": round(float(t_50), 4),
        "t_complete": round(float(t_complete), 4),
        "complete_reached": bool(complete_reached),
        "w_b_initial": round(w_b[0], 4),
        "w_b_final": round(w_b[-1], 4),
    }


def score_phase_vs_band(phase: Dict[str, Any], ref_band: List[float]) -> Dict[str, Any]:
    """Computes phase overlap, log10 IoU, midpoint match, and graded log10 distance."""
    w_lo, w_hi = float(ref_band[0]), float(ref_band[1])
    if not phase["flipped"] or phase["t_50"] is None:
        return {
            "midpoint_in_band": False,
            "phase_overlaps_band": False,
            "log10_iou": 0.0,
            "band_log10_err": None,
        }

    t_on = float(phase["t_onset"])
    t_50 = float(phase["t_50"])
    t_cmp = float(phase["t_complete"])

    mid_ok = (w_lo <= t_50 <= w_hi)
    overlap_ok = (max(t_on, w_lo) <= min(t_cmp, w_hi))

    lp0, lp1 = math.log10(max(5e-3, t_on)), math.log10(max(5e-3, t_cmp))
    lr0, lr1 = math.log10(max(5e-3, w_lo)), math.log10(max(5e-3, w_hi))
    inter = max(0.0, min(lp1, lr1) - max(lp0, lr0))
    union = max(1e-6, max(lp1, lr1) - min(lp0, lr0))
    iou = inter / union

    if mid_ok:
        err = 0.0
    else:
        err = min(abs(math.log10(max(5e-3, t_50) / w_lo)), abs(math.log10(max(5e-3, t_50) / w_hi)))

    return {
        "midpoint_in_band": bool(mid_ok),
        "phase_overlaps_band": bool(overlap_ok),
        "log10_iou": round(float(iou), 4),
        "band_log10_err": round(float(err), 4),
    }


def validate_benchmark_data(data: Dict[str, Any]) -> None:
    """Validates all formulas, SMILES, and control specs before evaluation."""
    def _chk_formula(f_items: List[Dict[str, Any]], tag: str) -> None:
        s = sum(float(x["quantity_pct"]) for x in f_items)
        if abs(s - 100.0) > 1e-3:
            raise ValueError(f"{tag}: quantity_pct sum={s} != 100")
        for x in f_items:
            if Chem.MolFromSmiles(x["smiles"]) is None:
                raise ValueError(f"{tag}: invalid SMILES for {x['name']}")

    for c in data["tier1_pairs"]:
        _chk_formula(c["formula"], c["id"])
    for c in data["tier2_pyramids"]:
        _chk_formula(c["formula"], c["id"])
    for g in data["tier3_comparative_laws"]:
        for r in g["runs"]:
            _chk_formula(r["formula"], f"{g['id']}:{r['label']}")
    for c in data["tier4_negative_controls"]:
        _chk_formula(c["formula"], c["id"])
        if float(c["max_eval_hours"]) <= 0.0:
            raise ValueError(f"{c['id']}: max_eval_hours must be > 0")


class TrajectoryEvaluator:
    """Runs and caches Stage 1 + Stage 3 dense trajectories and anchor semantics."""

    def __init__(self, engine: UserSemanticEngine, user: Any):
        self.engine = engine
        self.user = user
        self._cache: Dict[str, Dict[str, Any]] = {}

    def get_trajectory(
        self,
        formula_items: List[Dict[str, Any]],
        substrate: str,
        temp_celsius: float,
    ) -> Dict[str, Any]:
        ftup = to_engine_formula(formula_items)
        key = json.dumps({"f": ftup, "s": substrate, "t": round(float(temp_celsius), 2)}, sort_keys=True)
        if key in self._cache:
            return self._cache[key]

        raw_traj = self.engine.encode_formula_trajectory(
            formula=ftup,
            time_points_hours=DENSE_LOG_GRID,
            substrate=substrate,
            temp_celsius=temp_celsius,
        )

        comp_odts_ml: Dict[str, float] = {}
        comp_odts_emp: Dict[str, float] = {}
        for x in formula_items:
            comp_odts_ml[x["name"]] = float(
                get_odor_detection_threshold(
                    x["name"],
                    smiles=x["smiles"],
                    use_empirical_table=self.engine.use_empirical_odt_table,
                    use_non_odorant_rules=self.engine.use_non_odorant_rules,
                )
            )
            comp_odts_emp[x["name"]] = float(
                get_odor_detection_threshold(
                    x["name"],
                    smiles=x["smiles"],
                    use_empirical_table=True,
                    use_non_odorant_rules=True,
                )
            )

        times = list(DENSE_LOG_GRID)
        comp_names = [x["name"] for x in formula_items]
        flux: Dict[str, List[float]] = {n: [] for n in comp_names}
        occ: Dict[str, List[float]] = {n: [] for n in comp_names}
        oav: Dict[str, List[float]] = {n: [] for n in comp_names}
        occ_aud: Dict[str, List[float]] = {n: [] for n in comp_names}
        any_aud: List[bool] = []
        any_flux: List[bool] = []

        for t in times:
            snap = raw_traj[t]
            cp = snap["component_physical_states"]
            ow = snap["occupancy_weights"]
            row_any_aud = False
            row_tot_flux = 0.0
            for n in comp_names:
                fl = max(0.0, float(cp[n]["emission_rate_ug_s"]))
                row_tot_flux += fl
                flux[n].append(fl)
                log_c = float(cp[n]["mucus_log10_c"])
                ov = 10.0 ** (log_c - comp_odts_ml[n])
                oav[n].append(ov)
                oc = max(0.0, float(ow.get(n, 0.0)))
                occ[n].append(oc)
                if ov >= 1.0:
                    row_any_aud = True
                    occ_aud[n].append(oc)
                else:
                    occ_aud[n].append(0.0)
            any_aud.append(row_any_aud)
            any_flux.append(row_tot_flux > 1e-12)

        bundle = {
            "times": times,
            "raw_traj": raw_traj,
            "flux": flux,
            "occ": occ,
            "oav": oav,
            "occ_aud": occ_aud,
            "any_aud": any_aud,
            "any_flux": any_flux,
            "comp_names": comp_names,
            "odts_active": comp_odts_ml,
            "odts_emp": comp_odts_emp,
        }
        self._cache[key] = bundle
        return bundle

    def eval_semantics_at_anchors(
        self,
        raw_traj: Dict[float, Dict[str, Any]],
        anchors: List[float],
    ) -> Dict[float, Tuple[str, List[str], List[str]]]:
        """Evaluates Stage 3 semantics cleanly in chronological order at anchor timestamps."""
        prev_tag_name = None
        max_intensity_envelope = None
        prev_flux = None
        out: Dict[float, Tuple[str, List[str], List[str]]] = {}

        for t_hr in sorted(set(anchors)):
            snap = raw_traj[t_hr]
            curr_flux = float(snap.get("total_headspace_emission_ug_s", 0.0))
            if prev_flux is not None and curr_flux > prev_flux * 1.05:
                max_intensity_envelope = None

            avg_ox = sum(snap["autoxidation_levels"].values()) / max(1, len(snap["autoxidation_levels"]))
            autox_pct = round(avg_ox * 100.0, 2)

            single_scent = self.engine.predict_single_scent_at_t(
                snap=snap,
                user=self.user,
                prev_tag_name=prev_tag_name,
                max_intensity_envelope=max_intensity_envelope,
                autoxidation_pct=autox_pct,
                include_specialists=True,
            )
            prev_tag_name = single_scent.pop("_raw_tag", None)
            single_scent.pop("_score", None)
            max_intensity_envelope = single_scent["intensity_pct"]
            prev_flux = curr_flux

            tag_preds = self.user.predict_tags(
                snap["z_manifold_norm"],
                alpha=0.10,
                physical_states=snap.get("component_physical_states", {}),
                autoxidation_pct=autox_pct,
                v4_comp_sem=snap.get("v4_component_semantics"),
                occupancy_weights=snap.get("occupancy_weights"),
            )
            if autox_pct < 5.0:
                tag_preds["active_tags"] = [
                    t for t in tag_preds["active_tags"] if "oxid" not in t["tag_name"].lower()
                ]
            active_names = [t["tag_name"] for t in tag_preds["active_tags"]]
            out[t_hr] = (single_scent["smell_name"], active_names, list(single_scent.get("coarse_parents", [])))
        return out


def _nearest_grid(target_t: float, lo: float = 0.01, hi: float = 48.0) -> float:
    cands = [t for t in DENSE_LOG_GRID if lo <= t <= hi] or [t for t in DENSE_LOG_GRID if t > 0]
    lt = math.log10(max(5e-3, target_t))
    return min(cands, key=lambda x: abs(math.log10(max(5e-3, x)) - lt))


def _spearman_with_p(xs: List[float], ys: List[float]) -> Tuple[Optional[float], Optional[float]]:
    if len(xs) < 4:
        return None, None
    rho, pval = spearmanr(xs, ys)
    if np.isnan(rho):
        return None, None
    return round(float(rho), 4), float(pval)


def _diag_comp_summary(tr: Dict[str, Any], names: List[str]) -> str:
    parts = []
    for n in names:
        max_oav = max(tr["oav"][n]) if tr["oav"][n] else 0.0
        odt_act = tr["odts_active"].get(n, np.nan)
        odt_emp = tr["odts_emp"].get(n, np.nan)
        parts.append(f"{n}(maxOAV={max_oav:.2g}, ODT={odt_act:.2f}/emp={odt_emp:.2f})")
    return "; ".join(parts)


def evaluate_mode(
    mode_name: str,
    engine: UserSemanticEngine,
    data: Dict[str, Any],
) -> Dict[str, Any]:
    user = init_western_perfumer(engine)
    ev = TrajectoryEvaluator(engine, user)
    divergences: List[Dict[str, Any]] = []

    # ---- Tier 1: Diverse Pairs (High Contrast + Subtle Adjacent) ----
    t1_rows = []
    for c in data["tier1_pairs"]:
        tr = ev.get_trajectory(c["formula"], c["substrate"], c["temp_celsius"])
        ma, mb = c["mol_a"], c["mol_b"]
        act_phys = [(fa + fb) > 1e-12 for fa, fb in zip(tr["flux"][ma], tr["flux"][mb])]
        act_perc = [(oa >= 1.0 or ob >= 1.0) for oa, ob in zip(tr["oav"][ma], tr["oav"][mb])]

        ph_phys = extract_crossover_phase(tr["times"], tr["flux"][ma], tr["flux"][mb], act_phys)
        ph_perc = extract_crossover_phase(tr["times"], tr["occ_aud"][ma], tr["occ_aud"][mb], act_perc)

        sc_phys = score_phase_vs_band(ph_phys, c["ref_band_hours"])
        sc_perc = score_phase_vs_band(ph_perc, c["ref_band_hours"])

        # Self-phase anchors
        ta_target = min(0.10, ph_perc["t_onset"] * 0.6) if ph_perc["flipped"] and ph_perc["t_onset"] else 0.10
        tb_target = max(float(ph_perc["t_complete"]), float(ph_perc["t_50"]) * 1.3) if ph_perc["flipped"] else 12.0
        t_a = _nearest_grid(ta_target, lo=0.02, hi=0.50)
        t_b = _nearest_grid(tb_target, lo=max(t_a * 2.0, 1.0), hi=48.0)

        # Fixed wall-clock anchors (zero self-timing bias)
        fix_a = _nearest_grid(float(c["fixed_t_a"]), lo=0.01, hi=48.0)
        fix_b = _nearest_grid(float(c["fixed_t_b"]), lo=0.01, hi=48.0)

        sem_self = ev.eval_semantics_at_anchors(tr["raw_traj"], [t_a, t_b])
        sem_fixed = ev.eval_semantics_at_anchors(tr["raw_traj"], [fix_a, fix_b])

        self_a_ok = match_broad(sem_self[t_a][0], sem_self[t_a][1], c["broad_a"], sem_self[t_a][2])[1]
        self_b_ok = match_broad(sem_self[t_b][0], sem_self[t_b][1], c["broad_b"], sem_self[t_b][2])[1]
        fix_a_ok = match_broad(sem_fixed[fix_a][0], sem_fixed[fix_a][1], c["broad_a"], sem_fixed[fix_a][2])[1]
        fix_b_ok = match_broad(sem_fixed[fix_b][0], sem_fixed[fix_b][1], c["broad_b"], sem_fixed[fix_b][2])[1]

        if sc_phys["phase_overlaps_band"] != sc_perc["phase_overlaps_band"] or ph_phys["flipped"] != ph_perc["flipped"]:
            divergences.append({
                "tier": "Tier 1",
                "id": c["id"],
                "title": c["title"],
                "phys_status": f"ov={'Y' if sc_phys['phase_overlaps_band'] else 'N'}, t50={ph_phys['t_50']}",
                "perc_status": f"ov={'Y' if sc_perc['phase_overlaps_band'] else 'N'}, t50={ph_perc['t_50']}",
                "comp_oav_odt": _diag_comp_summary(tr, [ma, mb]),
            })

        t1_rows.append({
            "id": c["id"],
            "subtype": c["subtype"],
            "title": c["title"],
            "mol_a": ma,
            "mol_b": mb,
            "tgsc_a_h": float(c["tgsc_a_h"]),
            "ref_band": c["ref_band_hours"],
            "phys_phase": ph_phys,
            "phys_score": sc_phys,
            "perc_phase": ph_perc,
            "perc_score": sc_perc,
            "sem_self_both": bool(self_a_ok and self_b_ok),
            "sem_fixed_a": bool(fix_a_ok),
            "sem_fixed_b": bool(fix_b_ok),
            "sem_fixed_both": bool(fix_a_ok and fix_b_ok),
            "fixed_anchors": [fix_a, fix_b],
        })

    # ---- Tier 2: Multi-Component Top -> Heart -> Base Pyramids ----
    t2_rows = []
    for c in data["tier2_pyramids"]:
        tr = ev.get_trajectory(c["formula"], c["substrate"], c["temp_celsius"])
        m_top, m_heart, m_base = c["sequence"]

        def _extract_pair(layer: str, m1: str, m2: str) -> Dict[str, Any]:
            if layer == "phys":
                va, vb = tr["flux"][m1], tr["flux"][m2]
                act = [(a + b) > 1e-12 for a, b in zip(va, vb)]
            else:
                va, vb = tr["occ_aud"][m1], tr["occ_aud"][m2]
                act = [(oa >= 1.0 or ob >= 1.0) for oa, ob in zip(tr["oav"][m1], tr["oav"][m2])]
            return extract_crossover_phase(tr["times"], va, vb, act)

        th_phys = _extract_pair("phys", m_top, m_heart)
        hb_phys = _extract_pair("phys", m_heart, m_base)
        th_perc = _extract_pair("perc", m_top, m_heart)
        hb_perc = _extract_pair("perc", m_heart, m_base)

        ordered_phys = (
            th_phys["flipped"] and hb_phys["flipped"]
            and th_phys["t_50"] is not None and hb_phys["t_50"] is not None
            and float(th_phys["t_50"]) < float(hb_phys["t_50"])
        )
        ordered_perc = (
            th_perc["flipped"] and hb_perc["flipped"]
            and th_perc["t_50"] is not None and hb_perc["t_50"] is not None
            and float(th_perc["t_50"]) < float(hb_perc["t_50"])
        )

        # Self-phase anchors
        t1_anc = _nearest_grid(min(0.10, (th_perc["t_onset"] or 0.10) * 0.6), lo=0.03, hi=0.25)
        if ordered_perc:
            t2_mid = math.sqrt(max(0.05, float(th_perc["t_50"])) * max(0.10, float(hb_perc["t_50"])))
            t2_anc = _nearest_grid(t2_mid, lo=max(t1_anc * 1.5, 0.20), hi=14.0)
            t3_anc = _nearest_grid(max(float(hb_perc["t_complete"] or 12.0), float(hb_perc["t_50"]) * 1.3), lo=max(t2_anc * 1.5, 3.5), hi=48.0)
        else:
            t2_anc = 1.8
            t3_anc = 20.0

        sem_self = ev.eval_semantics_at_anchors(tr["raw_traj"], [t1_anc, t2_anc, t3_anc])
        fa1, fa2, fa3 = [_nearest_grid(float(x), lo=0.01, hi=48.0) for x in c["fixed_anchors"]]
        sem_fixed = ev.eval_semantics_at_anchors(tr["raw_traj"], [fa1, fa2, fa3])

        exp_b_top, exp_b_heart, exp_b_base = c["expected_broad_sequence"]
        s_self_top = match_broad(sem_self[t1_anc][0], sem_self[t1_anc][1], exp_b_top, sem_self[t1_anc][2])[1]
        s_self_heart = match_broad(sem_self[t2_anc][0], sem_self[t2_anc][1], exp_b_heart, sem_self[t2_anc][2])[1]
        s_self_base = match_broad(sem_self[t3_anc][0], sem_self[t3_anc][1], exp_b_base, sem_self[t3_anc][2])[1]

        s_fix_top = match_broad(sem_fixed[fa1][0], sem_fixed[fa1][1], exp_b_top, sem_fixed[fa1][2])[1]
        s_fix_heart = match_broad(sem_fixed[fa2][0], sem_fixed[fa2][1], exp_b_heart, sem_fixed[fa2][2])[1]
        s_fix_base = match_broad(sem_fixed[fa3][0], sem_fixed[fa3][1], exp_b_base, sem_fixed[fa3][2])[1]

        if ordered_phys != ordered_perc:
            divergences.append({
                "tier": "Tier 2",
                "id": c["id"],
                "title": c["title"],
                "phys_status": f"ord={'Y' if ordered_phys else 'N'} (TH={th_phys['t_50']}, HB={hb_phys['t_50']})",
                "perc_status": f"ord={'Y' if ordered_perc else 'N'} (TH={th_perc['t_50']}, HB={hb_perc['t_50']})",
                "comp_oav_odt": _diag_comp_summary(tr, c["sequence"]),
            })

        t2_rows.append({
            "id": c["id"],
            "title": c["title"],
            "sequence": c["sequence"],
            "phys_th": th_phys,
            "phys_hb": hb_phys,
            "phys_ordered": bool(ordered_phys),
            "perc_th": th_perc,
            "perc_hb": hb_perc,
            "perc_ordered": bool(ordered_perc),
            "sem_self_all3": bool(s_self_top and s_self_heart and s_self_base),
            "sem_fixed_top": bool(s_fix_top),
            "sem_fixed_heart": bool(s_fix_heart),
            "sem_fixed_base": bool(s_fix_base),
            "sem_fixed_all3": bool(s_fix_top and s_fix_heart and s_fix_base),
        })

    # ---- Tier 3: Comparative Physics Laws ----
    t3_rows = []
    for grp in data["tier3_comparative_laws"]:
        ma, mb = grp["mol_a"], grp["mol_b"]
        run_results = []
        last_tr = None
        for r in grp["runs"]:
            tr = ev.get_trajectory(r["formula"], r["substrate"], r["temp_celsius"])
            last_tr = tr
            act_phys = [(fa + fb) > 1e-12 for fa, fb in zip(tr["flux"][ma], tr["flux"][mb])]
            act_perc = [(oa >= 1.0 or ob >= 1.0) for oa, ob in zip(tr["oav"][ma], tr["oav"][mb])]
            ph_phys = extract_crossover_phase(tr["times"], tr["flux"][ma], tr["flux"][mb], act_phys)
            ph_perc = extract_crossover_phase(tr["times"], tr["occ_aud"][ma], tr["occ_aud"][mb], act_perc)
            run_results.append({
                "label": r["label"],
                "phys_t50": ph_phys["t_50"],
                "perc_t50": ph_perc["t_50"],
                "phys_flipped": ph_phys["flipped"],
                "perc_flipped": ph_perc["flipped"],
            })

        def _check_law(key: str) -> Tuple[bool, Optional[float]]:
            vals = [rr[key] for rr in run_results]
            if any(v is None for v in vals) or len(vals) < 2:
                return False, None
            fvals = [float(v) for v in vals]
            if grp["expected_relation"] == "strict_increasing":
                ok = all(fvals[i] < fvals[i + 1] for i in range(len(fvals) - 1))
                ratio = fvals[-1] / max(1e-6, fvals[0])
            else:
                ok = all(fvals[i] > fvals[i + 1] for i in range(len(fvals) - 1))
                ratio = fvals[0] / max(1e-6, fvals[-1])
            return bool(ok), round(float(math.log10(max(1e-6, ratio))), 4)

        phys_ok, phys_shift = _check_law("phys_t50")
        perc_ok, perc_shift = _check_law("perc_t50")
        if phys_ok != perc_ok and last_tr is not None:
            divergences.append({
                "tier": "Tier 3",
                "id": grp["id"],
                "title": grp["title"],
                "phys_status": "PASS (" + ", ".join(f"{rr['label']}:{rr['phys_t50']}" for rr in run_results) + ")" if phys_ok else "FAIL",
                "perc_status": "PASS" if perc_ok else "FAIL (" + ", ".join(f"{rr['label']}:{rr['perc_t50']}" for rr in run_results) + ")",
                "comp_oav_odt": _diag_comp_summary(last_tr, [ma, mb]),
            })

        t3_rows.append({
            "id": grp["id"],
            "title": grp["title"],
            "law_type": grp["law_type"],
            "expected_relation": grp["expected_relation"],
            "runs": run_results,
            "phys_pass": phys_ok,
            "phys_log10_span": phys_shift,
            "perc_pass": perc_ok,
            "perc_log10_span": perc_shift,
        })

    # ---- Tier 4: Valid Negative Controls ----
    t4_rows = []
    for c in data["tier4_negative_controls"]:
        tr = ev.get_trajectory(c["formula"], c["substrate"], c["temp_celsius"])
        ma, mb = c["mol_a"], c["mol_b"]
        max_h = float(c["max_eval_hours"])

        def _eval_ctrl(val_a: List[float], val_b: List[float], act_list: List[bool]) -> Tuple[bool, Optional[float], Optional[float], int]:
            w_bs = []
            for t, a, b, act in zip(tr["times"], val_a, val_b, act_list):
                if t <= max_h + 1e-9 and act and (a + b) > 1e-12:
                    w_bs.append(float(b) / float(a + b))
            if not w_bs:
                return False, None, None, 0
            if c["control_type"] == "co_dominant":
                seen_low = False
                seen_high = False
                rev = False
                for w in w_bs:
                    if w < 0.30:
                        if seen_high:
                            rev = True
                        seen_low = True
                    elif w > 0.70:
                        if seen_low:
                            rev = True
                        seen_high = True
                ok = (not rev) and (not (max(w_bs) > 0.80 and min(w_bs) > 0.70)) and (not (min(w_bs) < 0.20 and max(w_bs) < 0.30))
                return bool(ok), round(min(w_bs), 3), round(max(w_bs), 3), len(w_bs)
            else:
                ok = max(w_bs) <= 0.50
                return bool(ok), round(min(w_bs), 3), round(max(w_bs), 3), len(w_bs)

        act_phys = [(fa + fb) > 1e-12 for fa, fb in zip(tr["flux"][ma], tr["flux"][mb])]
        act_perc = [(oa >= 1.0 or ob >= 1.0) for oa, ob in zip(tr["oav"][ma], tr["oav"][mb])]
        c_phys_ok, pmin, pmax, pn = _eval_ctrl(tr["flux"][ma], tr["flux"][mb], act_phys)
        c_perc_ok, emin, emax, en = _eval_ctrl(tr["occ_aud"][ma], tr["occ_aud"][mb], act_perc)

        t4_rows.append({
            "id": c["id"],
            "title": c["title"],
            "control_type": c["control_type"],
            "max_eval_hours": max_h,
            "phys_pass": c_phys_ok,
            "phys_wb_range": [pmin, pmax],
            "phys_n_pts": pn,
            "perc_pass": c_perc_ok,
            "perc_wb_range": [emin, emax],
            "perc_n_pts": en,
        })

    # Aggregate summaries
    def _t1_agg(rows: List[Dict[str, Any]], phase_key: str, score_key: str) -> Dict[str, Any]:
        n = len(rows)
        flips = sum(1 for r in rows if r[phase_key]["flipped"])
        ov = sum(1 for r in rows if r[score_key]["phase_overlaps_band"])
        mid = sum(1 for r in rows if r[score_key]["midpoint_in_band"])
        ious = [r[score_key]["log10_iou"] for r in rows]
        errs = [r[score_key]["band_log10_err"] for r in rows if r[score_key]["band_log10_err"] is not None]
        pts_x = [r["tgsc_a_h"] for r in rows if r[phase_key]["flipped"] and r[phase_key]["t_50"] is not None]
        pts_y = [r[phase_key]["t_50"] for r in rows if r[phase_key]["flipped"] and r[phase_key]["t_50"] is not None]
        rho, pval = _spearman_with_p(pts_x, pts_y)
        return {
            "n": n,
            "flips": flips,
            "flip_rate": flips / max(1, n),
            "overlaps": ov,
            "overlap_rate": ov / max(1, n),
            "midpoints": mid,
            "midpoint_rate": mid / max(1, n),
            "mean_log10_iou": float(np.mean(ious)) if ious else 0.0,
            "median_band_log10_err": float(np.median(errs)) if errs else None,
            "spearman_tgsc_a": rho,
            "spearman_p_val": pval,
        }

    hc_rows = [r for r in t1_rows if r["subtype"] == "high_contrast"]
    sub_rows = [r for r in t1_rows if r["subtype"] == "subtle_adjacent"]

    law_types = ("ratio_monotonic", "temp_monotonic", "solvent_matrix", "fixative_trapping")
    t3_by_law: Dict[str, Dict[str, int]] = {}
    for ltype in law_types:
        sub = [r for r in t3_rows if r["law_type"] == ltype]
        t3_by_law[ltype] = {
            "n": len(sub),
            "phys_pass": sum(1 for r in sub if r["phys_pass"]),
            "perc_pass": sum(1 for r in sub if r["perc_pass"]),
        }

    return {
        "mode": mode_name,
        "tier1": {
            "phys": _t1_agg(t1_rows, "phys_phase", "phys_score"),
            "perc": _t1_agg(t1_rows, "perc_phase", "perc_score"),
            "high_contrast": {
                "phys": _t1_agg(hc_rows, "phys_phase", "phys_score"),
                "perc": _t1_agg(hc_rows, "perc_phase", "perc_score"),
            },
            "subtle_adjacent": {
                "phys": _t1_agg(sub_rows, "phys_phase", "phys_score"),
                "perc": _t1_agg(sub_rows, "perc_phase", "perc_score"),
            },
            "sem_self_hits": sum(1 for r in t1_rows if r["sem_self_both"]),
            "sem_self_acc": sum(1 for r in t1_rows if r["sem_self_both"]) / len(t1_rows),
            "sem_fixed_hits": sum(1 for r in t1_rows if r["sem_fixed_both"]),
            "sem_fixed_acc": sum(1 for r in t1_rows if r["sem_fixed_both"]) / len(t1_rows),
            "rows": t1_rows,
        },
        "tier2": {
            "n": len(t2_rows),
            "phys_th": sum(1 for r in t2_rows if r["phys_th"]["flipped"]),
            "phys_hb": sum(1 for r in t2_rows if r["phys_hb"]["flipped"]),
            "phys_ordered": sum(1 for r in t2_rows if r["phys_ordered"]),
            "perc_th": sum(1 for r in t2_rows if r["perc_th"]["flipped"]),
            "perc_hb": sum(1 for r in t2_rows if r["perc_hb"]["flipped"]),
            "perc_ordered": sum(1 for r in t2_rows if r["perc_ordered"]),
            "sem_self_all3": sum(1 for r in t2_rows if r["sem_self_all3"]),
            "sem_fixed_all3": sum(1 for r in t2_rows if r["sem_fixed_all3"]),
            "rows": t2_rows,
        },
        "tier3": {
            "n": len(t3_rows),
            "phys_pass": sum(1 for r in t3_rows if r["phys_pass"]),
            "perc_pass": sum(1 for r in t3_rows if r["perc_pass"]),
            "by_law": t3_by_law,
            "rows": t3_rows,
        },
        "tier4": {
            "n": len(t4_rows),
            "phys_pass": sum(1 for r in t4_rows if r["phys_pass"]),
            "perc_pass": sum(1 for r in t4_rows if r["perc_pass"]),
            "rows": t4_rows,
        },
        "divergences": divergences,
    }


def _fmt_phase(ph: Dict[str, Any]) -> str:
    if not ph["flipped"] or ph["t_50"] is None:
        return f"None (`wB:{ph['w_b_initial']}->{ph['w_b_final']}`)"
    suffix = "" if ph["complete_reached"] else "+"
    return f"[{ph['t_onset']:.2g}–**{ph['t_50']:.2g}**–{ph['t_complete']:.2g}{suffix}]h"


def _fmt_p(p: Optional[float]) -> str:
    if p is None:
        return "N/A"
    return f"{p:.2e}" if p < 0.001 else f"{p:.4f}"


def write_markdown_report(strict_res: Dict[str, Any], prod_res: Dict[str, Any], elapsed_s: float) -> None:
    lines: List[str] = []
    lines.append("# AuraSense Benchmark Report: Suite 3 v2.1 (Upgraded Dual-Layer Crossover Phase)")
    lines.append("")
    lines.append(f"- **Runtime:** {elapsed_s:.2f}s (CPU, Dense 26-point log grid `[0.0..48.0]h`, continuous `[t_onset(30%), t_50(50%), t_complete(70%)]` phase interpolation)")
    lines.append("- **Upgrades in v2.1:** Expanded Tier 1 to **25 pairs** (20 `high_contrast` + 5 `subtle_adjacent`) with tighter ~1-decade reference bands, **Rank Spearman $\\rho(t_{50}, \\text{TGSC}_A)$ + p-value**, **Fixed-Clock vs. Self-Phase semantics**, **Fixed-Base Ratio + Fixative Trapping** comparative physics laws, and **Physics-vs-Perception divergence diagnostics**.")
    lines.append("")

    # Summary Table
    lines.append("## Executive Summary (Physics vs. Perception | Strict ML vs. Production)")
    lines.append("")
    lines.append("| Tier & Metric | Strict ML — Layer 1 (Physics) | Strict ML — Layer 2 (Perception) | Production — Layer 1 (Physics) | Production — Layer 2 (Perception) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")

    s1p, s1e = strict_res["tier1"]["phys"], strict_res["tier1"]["perc"]
    p1p, p1e = prod_res["tier1"]["phys"], prod_res["tier1"]["perc"]
    n1 = s1p["n"]
    lines.append(f"| **Tier 1 (`N={n1}`): Rank Spearman $\\rho(t_{{50}}, \\text{{TGSC}}_A)$** | **{s1p['spearman_tgsc_a']}** ($p={_fmt_p(s1p['spearman_p_val'])}$) | **{s1e['spearman_tgsc_a']}** ($p={_fmt_p(s1e['spearman_p_val'])}$) | **{p1p['spearman_tgsc_a']}** ($p={_fmt_p(p1p['spearman_p_val'])}$) | **{p1e['spearman_tgsc_a']}** ($p={_fmt_p(p1e['spearman_p_val'])}$) |")
    lines.append(f"| **Tier 1 (`N={n1}`): Flip Rate** | {s1p['flips']}/{n1} ({s1p['flip_rate']*100:.1f}%) | {s1e['flips']}/{n1} ({s1e['flip_rate']*100:.1f}%) | {p1p['flips']}/{n1} ({p1p['flip_rate']*100:.1f}%) | {p1e['flips']}/{n1} ({p1e['flip_rate']*100:.1f}%) |")
    lines.append(f"| **Tier 1 (`N={n1}`): Phase Overlap (`~1 dec` band)** | {s1p['overlaps']}/{n1} ({s1p['overlap_rate']*100:.1f}%) | {s1e['overlaps']}/{n1} ({s1e['overlap_rate']*100:.1f}%) | {p1p['overlaps']}/{n1} ({p1p['overlap_rate']*100:.1f}%) | {p1e['overlaps']}/{n1} ({p1e['overlap_rate']*100:.1f}%) |")
    lines.append(f"| **Tier 1 (`N={n1}`): Midpoint `t_50` in Band** | {s1p['midpoints']}/{n1} ({s1p['midpoint_rate']*100:.1f}%) | {s1e['midpoints']}/{n1} ({s1e['midpoint_rate']*100:.1f}%) | {p1p['midpoints']}/{n1} ({p1p['midpoint_rate']*100:.1f}%) | {p1e['midpoints']}/{n1} ({p1e['midpoint_rate']*100:.1f}%) |")
    lines.append(f"| **Tier 1: Mean Log10 IoU / Median Band Err** | {s1p['mean_log10_iou']:.3f} / {s1p['median_band_log10_err']} | {s1e['mean_log10_iou']:.3f} / {s1e['median_band_log10_err']} | {p1p['mean_log10_iou']:.3f} / {p1p['median_band_log10_err']} | {p1e['mean_log10_iou']:.3f} / {p1e['median_band_log10_err']} |")
    lines.append(f"| **Tier 1: Self-Phase vs. Fixed-Clock Semantics** | — | Self **{strict_res['tier1']['sem_self_hits']}/{n1}** / Fixed **{strict_res['tier1']['sem_fixed_hits']}/{n1}** | — | Self **{prod_res['tier1']['sem_self_hits']}/{n1}** / Fixed **{prod_res['tier1']['sem_fixed_hits']}/{n1}** |")

    s2, p2 = strict_res["tier2"], prod_res["tier2"]
    n2 = s2["n"]
    lines.append(f"| **Tier 2 (`N={n2}`): Full Ordered Pyramid (`T→H→B`)** | **{s2['phys_ordered']}/{n2} ({s2['phys_ordered']/n2*100:.1f}%)** | **{s2['perc_ordered']}/{n2} ({s2['perc_ordered']/n2*100:.1f}%)** | **{p2['phys_ordered']}/{n2} ({p2['phys_ordered']/n2*100:.1f}%)** | **{p2['perc_ordered']}/{n2} ({p2['perc_ordered']/n2*100:.1f}%)** |")
    lines.append(f"| **Tier 2 (`N={n2}`): Self vs. Fixed All-3 Semantics** | — | Self **{s2['sem_self_all3']}/{n2}** / Fixed **{s2['sem_fixed_all3']}/{n2}** | — | Self **{p2['sem_self_all3']}/{n2}** / Fixed **{p2['sem_fixed_all3']}/{n2}** |")

    s3, p3 = strict_res["tier3"], prod_res["tier3"]
    n3 = s3["n"]
    lines.append(f"| **Tier 3 (`N={n3}`): Comparative Physics Laws** | **{s3['phys_pass']}/{n3} ({s3['phys_pass']/n3*100:.1f}%)** | **{s3['perc_pass']}/{n3} ({s3['perc_pass']/n3*100:.1f}%)** | **{p3['phys_pass']}/{n3} ({p3['phys_pass']/n3*100:.1f}%)** | **{p3['perc_pass']}/{n3} ({p3['perc_pass']/n3*100:.1f}%)** |")

    s4, p4 = strict_res["tier4"], prod_res["tier4"]
    n4 = s4["n"]
    lines.append(f"| **Tier 4 (`N={n4}`): Negative Controls** | **{s4['phys_pass']}/{n4} ({s4['phys_pass']/n4*100:.1f}%)** | **{s4['perc_pass']}/{n4} ({s4['perc_pass']/n4*100:.1f}%)** | **{p4['phys_pass']}/{n4} ({p4['phys_pass']/n4*100:.1f}%)** | **{p4['perc_pass']}/{n4} ({p4['perc_pass']/n4*100:.1f}%)** |")
    lines.append("")

    # Tier 1 Subtype Breakdown
    lines.append("## Tier 1 Subtype Breakdown (`high_contrast` vs `subtle_adjacent`, Strict ML)")
    lines.append("")
    lines.append("| Subtype | N | Phys Flip | Phys Ov | Phys Spearman $\\rho$ | Perc Flip | Perc Ov | Perc `t_50` In-Band | Perc Spearman $\\rho$ |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for st in ("high_contrast", "subtle_adjacent"):
        sp = strict_res["tier1"][st]["phys"]
        se = strict_res["tier1"][st]["perc"]
        lines.append(
            f"| `{st}` | {sp['n']} | {sp['flips']}/{sp['n']} | {sp['overlaps']}/{sp['n']} | {sp['spearman_tgsc_a']} | "
            f"{se['flips']}/{se['n']} | {se['overlaps']}/{se['n']} | {se['midpoints']}/{se['n']} | {se['spearman_tgsc_a']} |"
        )
    lines.append("")

    # Tier 3 Breakdown
    lines.append("## Tier 3 Comparative Laws Breakdown (Strict ML vs Production Perception)")
    lines.append("")
    lines.append("| Law Type | N | Strict ML Physics | Strict ML Perception | Production Perception |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    for ltype in ("ratio_monotonic", "temp_monotonic", "solvent_matrix", "fixative_trapping"):
        d = s3["by_law"][ltype]
        dp = p3["by_law"][ltype]
        lines.append(
            f"| `{ltype}` | {d['n']} | {d['phys_pass']}/{d['n']} ({d['phys_pass']/d['n']*100:.1f}%) | "
            f"{d['perc_pass']}/{d['n']} ({d['perc_pass']/d['n']*100:.1f}%) | {dp['perc_pass']}/{dp['n']} ({dp['perc_pass']/dp['n']*100:.1f}%) |"
        )
    lines.append("")

    # Tier 1 Details
    lines.append("## Tier 1 Details: 25 Pairs (Strict ML)")
    lines.append("")
    lines.append("| ID | Subtype | Title | Ref Band | Phys `[on–50–cmp]` | Phys Ov | Perc `[on–50–cmp]` | Perc Ov | Self A/B | Fixed A/B |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |")
    for r in strict_res["tier1"]["rows"]:
        band = f"[{r['ref_band'][0]}, {r['ref_band'][1]}]h"
        pov = "✓" if r["phys_score"]["phase_overlaps_band"] else "✗"
        eov = "✓" if r["perc_score"]["phase_overlaps_band"] else "✗"
        ss = "✓" if r["sem_self_both"] else "✗"
        sf = f"{'✓' if r['sem_fixed_a'] else '✗'}/{'✓' if r['sem_fixed_b'] else '✗'}"
        lines.append(f"| {r['id']} | `{r['subtype']}` | {r['title']} | {band} | {_fmt_phase(r['phys_phase'])} | {pov} | {_fmt_phase(r['perc_phase'])} | {eov} | {ss} | {sf} |")
    lines.append("")

    # Tier 2 Details
    lines.append("## Tier 2 Details: Multi-Component Top → Heart → Base Pyramids (Strict ML)")
    lines.append("")
    lines.append("| ID | Sequence (`T → H → B`) | Phys `T→H` | Phys `H→B` | Phys Ord | Perc `T→H` | Perc `H→B` | Perc Ord | Sem Self | Sem Fixed `T/H/B` |")
    lines.append("| :--- | :--- | :--- | :--- | :---: | :--- | :--- | :---: | :---: | :---: |")
    for r in s2["rows"]:
        seq_s = " → ".join(r["sequence"])
        sf = f"{'✓' if r['sem_fixed_top'] else '✗'}/{'✓' if r['sem_fixed_heart'] else '✗'}/{'✓' if r['sem_fixed_base'] else '✗'}"
        lines.append(
            f"| {r['id']} | {seq_s} | {_fmt_phase(r['phys_th'])} | {_fmt_phase(r['phys_hb'])} | {'✓' if r['phys_ordered'] else '✗'} | "
            f"{_fmt_phase(r['perc_th'])} | {_fmt_phase(r['perc_hb'])} | {'✓' if r['perc_ordered'] else '✗'} | "
            f"{'✓' if r['sem_self_all3'] else '✗'} | {sf} |"
        )
    lines.append("")

    # Tier 3 Details
    lines.append("## Tier 3 Details: Objective Comparative Laws (Strict ML)")
    lines.append("")
    lines.append("| ID | Title | Phys `t_50` Values | Phys Pass | Perc `t_50` Values | Perc Pass |")
    lines.append("| :--- | :--- | :--- | :---: | :--- | :---: |")
    for r in s3["rows"]:
        pvals = ", ".join(f"{rr['label']}:{round(rr['phys_t50'], 2) if rr['phys_t50'] is not None else 'None'}" for rr in r["runs"])
        evals = ", ".join(f"{rr['label']}:{round(rr['perc_t50'], 2) if rr['perc_t50'] is not None else 'None'}" for rr in r["runs"])
        lines.append(f"| {r['id']} | {r['title']} | {pvals} | {'✓' if r['phys_pass'] else '✗'} | {evals} | {'✓' if r['perc_pass'] else '✗'} |")
    lines.append("")

    # Tier 4 Details
    lines.append("## Tier 4 Details: Valid Negative Controls (Strict ML)")
    lines.append("")
    lines.append("| ID | Title | Type | Eval Window | Phys `wB` Range | Phys Pass | Perc `wB` Range | Perc Pass |")
    lines.append("| :--- | :--- | :--- | ---: | :--- | :---: | :--- | :---: |")
    for r in s4["rows"]:
        lines.append(
            f"| {r['id']} | {r['title']} | `{r['control_type']}` | 0–{r['max_eval_hours']:.0f}h | "
            f"{r['phys_wb_range']} | {'✓' if r['phys_pass'] else '✗'} | {r['perc_wb_range']} | {'✓' if r['perc_pass'] else '✗'} |"
        )
    lines.append("")

    # Automated Divergence Diagnostic Table
    lines.append("## Model Gap Diagnostic: Physics vs. Perception Divergences (Strict ML)")
    lines.append("")
    if strict_res["divergences"]:
        lines.append("| Tier | ID | Title | Layer 1 Physics | Layer 2 Perception | Component Max OAV & ODT (Strict ML / Emp) |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
        for d in strict_res["divergences"]:
            lines.append(f"| {d['tier']} | {d['id']} | {d['title']} | {d['phys_status']} | {d['perc_status']} | {d['comp_oav_odt']} |")
    else:
        lines.append("_Zero Physics-vs-Perception divergences in Strict ML Mode._")
    lines.append("")

    OUT_MD_PATH.write_text("\n".join(lines))
    print(f"Wrote report to {OUT_MD_PATH}")


def main() -> None:
    t0 = time.time()
    data = json.loads(BENCH3_V2_PATH.read_text())
    validate_benchmark_data(data)

    print("Running Suite 3 v2.1 in Strict ML Mode...")
    eng_strict = UserSemanticEngine(
        device="cpu",
        use_empirical_refs=False,
        use_empirical_odt_table=False,
        use_non_odorant_rules=True,
        use_heuristic_overrides=False,
    )
    strict_res = evaluate_mode("Strict ML Mode", eng_strict, data)

    print("Running Suite 3 v2.1 in Production Mode...")
    eng_prod = UserSemanticEngine(
        device="cpu",
        use_empirical_refs=True,
        use_empirical_odt_table=True,
        use_non_odorant_rules=True,
        use_heuristic_overrides=True,
    )
    prod_res = evaluate_mode("Production Mode", eng_prod, data)

    elapsed = time.time() - t0
    OUT_JSON_PATH.write_text(json.dumps({"strict_ml": strict_res, "production": prod_res, "elapsed_s": round(elapsed, 2)}, indent=2))
    write_markdown_report(strict_res, prod_res, elapsed)
    print(f"Done in {elapsed:.2f}s. JSON saved to {OUT_JSON_PATH}")


if __name__ == "__main__":
    main()
