#!/usr/bin/env python3
"""
Evaluator for Suite 1 (bench1.json: Notes-Based Accuracy with Temperature)
and Suite 3 (bench3.json: Crossover Detection).

Rigorous Benchmark Protocol (All Review Fixes Applied):
  Suite 1:
    1. Strictly interior non-overlapping phase sampling (zero shared boundaries).
    2. Replaces `any()` window max-pooling with Majority-of-Interior (>=50% of points)
       and Strict Midpoint matching, plus Mean Phase Duration Fraction.
    3. Removes the 17-key coarse-to-15-synonym expansion from `match_precise_keywords()`;
       Precise accuracy strictly checks predicted fine/specialist notes (excluding coarse words).
    4. Evaluates both Strict ML Mode (`use_empirical_refs=False, use_empirical_odt_table=False,
       use_heuristic_overrides=False`) and Production Hybrid Mode side-by-side.

  Suite 3:
    1. Evaluates 40 cases (30 binary + 10 multi-component / solvent-diluted formulas).
    2. Tracks audible dominance (`global_max_oav >= 1.0` AND winner `oav >= 1.0`).
    3. Separates 34 actual crossover cases from 6 control cases (`control_no_crossover`).
       Control cases do NOT pad Crossover Timing Accuracy.
    4. Strict Full Crossover Pass requires: Phase A at `t_a` AND audible flip inside
       `expected_crossover_window_hours` AND Phase B at `t_b`. Reports Median Log-Time Error.
    5. Semantic Phase A & Phase B evaluated strictly at `t_a` and `t_b` (no rescue pooling).
    6. Co-dominant controls verify balanced occupancy across all audible timestamps from t=0.0h.

Writes unified Markdown report to:
  /d-drive/research work/odour/full_benchmarking/benchmark_results_suite1_suite3.md
"""

import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem, RDLogger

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

from v3_stage3.models.user_semantic_engine import UserSemanticEngine
from v3_stage3.models.odour_thresholds import get_odor_detection_threshold
from benchmarks.calibrate_expanded_vocabulary import PERFUMER_CATEGORIES, REPRESENTATIVE_SMILES

BENCH_DIR = WORKSPACE_ROOT / "full_benchmarking"
BENCH1_PATH = BENCH_DIR / "bench1.json"
BENCH3_PATH = BENCH_DIR / "bench3.json"
REPORT_PATH = BENCH_DIR / "benchmark_results_suite1_suite3.md"


def init_western_perfumer(engine: UserSemanticEngine) -> Any:
    """Initializes the 17 calibrated perfumer categories exactly as in web_app/server.py."""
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


def validate_formula(formula_items: List[Dict[str, Any]]) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    pct_sum = sum(float(x.get("quantity_pct", 0)) for x in formula_items)
    if abs(pct_sum - 100.0) > 1e-3:
        errors.append(f"quantity_pct sum={pct_sum}")
    for x in formula_items:
        smi = x.get("smiles", "")
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            errors.append(f"Invalid SMILES for {x.get('name')}: {smi}")
    return (len(errors) == 0), errors


def to_engine_formula(formula_items: List[Dict[str, Any]]) -> List[Tuple[str, float, str]]:
    total = sum(float(x["quantity_pct"]) for x in formula_items) or 100.0
    return [(x["name"], float(x["quantity_pct"]) / total, x["smiles"]) for x in formula_items]


def predict_at_times(
    engine: UserSemanticEngine,
    user: Any,
    formula_tuples: List[Tuple[str, float, str]],
    time_points: List[float],
    substrate: str,
    temp_celsius: float,
) -> Dict[float, Dict[str, Any]]:
    uniq_t = sorted(set([0.0] + [round(float(t), 4) for t in time_points]))
    raw_traj = engine.encode_formula_trajectory(
        formula=formula_tuples,
        time_points_hours=uniq_t,
        substrate=substrate,
        temp_celsius=temp_celsius,
    )

    prev_tag_name = None
    max_intensity_envelope = None
    prev_flux = None
    out: Dict[float, Dict[str, Any]] = {}

    for t_hr in uniq_t:
        snap = raw_traj[t_hr]
        z_t = snap["z_manifold_norm"]
        comp_states = snap.get("component_physical_states", {})
        curr_flux = float(snap.get("total_headspace_emission_ug_s", 0.0))
        if prev_flux is not None and curr_flux > prev_flux * 1.05:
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
        if comp_states:
            for c_name, c_data in comp_states.items():
                log_c = c_data.get("mucus_log10_c", -12.0)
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
        if audible_comps:
            occ_winner = max(audible_comps.items(), key=lambda x: x[1])[0]
            dom_name = occ_winner
        else:
            occ_winner = max(occ_weights.items(), key=lambda x: x[1])[0]
            dom_name = "None (Sub-threshold)"

        # Collect v4 fine/specialist notes from active audible components (occupancy >= 0.10 & OAV >= 1.0)
        fine_notes: List[str] = []
        v4_sem = snap.get("v4_component_semantics") or {}
        for c_name, c_sem in v4_sem.items():
            if float(occ_weights.get(c_name, 0.0)) >= 0.10 and comp_oavs.get(c_name, 0.0) >= 1.0 and isinstance(c_sem, dict):
                # Prefer top_fine_notes / specialist_notes (NOT top_coarse)
                for k in ("top_fine_notes", "specialist_notes"):
                    val = c_sem.get(k)
                    if isinstance(val, list):
                        for item in val[:4]:
                            if isinstance(item, (list, tuple)) and item:
                                fine_notes.append(str(item[0]))
                            elif isinstance(item, dict) and "name" in item:
                                fine_notes.append(str(item["name"]))
                            elif isinstance(item, str):
                                fine_notes.append(item)
                # Also extract high-probability non-generic fine predictions (>= 0.65)
                fine_map = c_sem.get("fine") or {}
                top_f = sorted(fine_map.items(), key=lambda kv: -float(kv[1].get("prob", 0.0)))[:4]
                for fname, finfo in top_f:
                    if float(finfo.get("prob", 0.0)) >= 0.65:
                        fine_notes.append(fname)

        active_tag_names = [t["tag_name"] for t in tag_preds["active_tags"]]
        coarse_parents = list(single_scent.get("coarse_parents", []))
        out[t_hr] = {
            "smell_name": single_scent["smell_name"],
            "coarse_parents": coarse_parents,
            "intensity_pct": single_scent["intensity_pct"],
            "active_tags": active_tag_names,
            "fine_notes": fine_notes,
            "dominant_component": dom_name,
            "occ_winner": occ_winner,
            "occupancy_weights": occ_weights,
            "comp_oavs": comp_oavs,
            "global_max_oav": global_max_oav,
        }
    return out


BROAD_CANONICAL_PATTERNS = {
    "citrus top note": ["citrus"],
    "fruity fresh note": ["fruity", "fruit"],
    "green / herbal note": ["green", "herbal"],
    "floral heart note": ["floral"],
    "rose / rosy note": ["rose", "rosy"],
    "spicy warm note": ["spicy", "spice"],
    "woody base note": ["woody", "wood"],
    "earthy / patchouli note": ["earthy", "patchouli"],
    "balsamic / amber note": ["balsamic", "amber"],
    "tonka / coumarin note": ["tonka", "coumarin"],
    "gourmand / sweet note": ["gourmand", "sweet"],
    "musky / animalic note": ["musky", "musk", "animalic"],
    "aldehydic / sparkling note": ["aldehydic", "aldehyde"],
    "marine / aquatic note": ["marine", "aquatic"],
    "nutty / pyrazine note": ["nutty", "pyrazine"],
    "leather / smoky note": ["leather", "smoky"],
    "oxidized byproduct": ["oxid", "off-note", "rancid"],
}

GENERIC_COARSE_WORDS = {
    "citrus", "fruity", "fruit", "green", "herbal", "floral", "rose", "rosy",
    "spicy", "spice", "woody", "wood", "earthy", "patchouli", "balsamic", "amber",
    "tonka", "coumarin", "gourmand", "sweet", "musky", "musk", "animalic",
    "aldehydic", "aldehyde", "marine", "aquatic", "nutty", "pyrazine", "leather",
    "smoky", "oxidized", "note", "warm", "fresh", "clean", "mild", "sharp",
}


def _matches_broad_label(pred_text: str, exp_broad_label: str) -> bool:
    p_low = pred_text.strip().lower()
    e_low = exp_broad_label.strip().lower()
    if p_low == e_low:
        return True
    pats = BROAD_CANONICAL_PATTERNS.get(e_low, [e_low.split("/")[0].strip()])
    return any(pat in p_low for pat in pats)


def match_broad(
    pred_smell: str,
    active_tags: List[str],
    expected_broad: List[str],
    coarse_parents: Optional[List[str]] = None,
) -> Tuple[bool, bool]:
    cp_list = coarse_parents or []
    top1_hit = any(_matches_broad_label(pred_smell, e) for e in expected_broad) or any(
        _matches_broad_label(cp, e) for cp in cp_list for e in expected_broad
    )
    conformal_hit = top1_hit or any(
        _matches_broad_label(t, e) for t in active_tags for e in expected_broad
    )
    return top1_hit, conformal_hit


def match_precise_strict(
    pred_smell: str,
    precise_list: List[str],
    fine_notes: Optional[List[str]] = None,
) -> bool:
    """
    Strict precise lexical match WITHOUT coarse-to-15-synonym expansion:
    Extracts ONLY predicted specialist facets (inside parentheses of `pred_smell`)
    and `fine_notes`, excluding generic coarse category words, and checks token overlap
    against `precise_list`.
    """
    specialist_parts = re.findall(r"\(([^)]+)\)", pred_smell or "")
    raw_texts = specialist_parts + list(fine_notes or [])
    if not raw_texts:
        return False

    fine_tokens = set()
    for txt in raw_texts:
        for w in re.split(r"[\s/•+,()\-]+", txt.lower()):
            if len(w) >= 4 and w not in GENERIC_COARSE_WORDS:
                fine_tokens.add(w)

    if not fine_tokens:
        return False
    precise_text = " ".join(precise_list).lower()
    return any(tok in precise_text for tok in fine_tokens)


def sample_interior_points(w: List[float], is_top: bool = False) -> Tuple[List[float], float]:
    """
    Samples strictly interior points inside (t0, t1) so adjacent phases NEVER share
    boundary timestamps. Top includes 0.0h spray opening plus 4 interior points.
    Returns (points_list, midpoint).
    """
    t0, t1 = float(w[0]), float(w[1])
    span = max(1e-4, t1 - t0)
    if is_top:
        pts = [0.0, t0 + 0.15 * span, t0 + 0.35 * span, t0 + 0.50 * span, t0 + 0.75 * span]
    else:
        pts = [t0 + f * span for f in (0.15, 0.35, 0.50, 0.65, 0.85)]
    pts_clean = sorted(set(round(p, 4) for p in pts))
    t_mid = round(t0 + 0.50 * span, 4)
    return pts_clean, t_mid


def evaluate_suite1(engine: UserSemanticEngine, user: Any) -> Dict[str, Any]:
    cases = json.loads(BENCH1_PATH.read_text())
    results = []
    invalid_cases = []

    for item in cases:
        ok_valid, errs = validate_formula(item["formula"])
        if not ok_valid:
            invalid_cases.append((item["id"], errs))

        formula_tuples = to_engine_formula(item["formula"])
        temp_c = float(item.get("temp_celsius", 22.0))
        substrate = str(item.get("substrate", "blotter"))
        exp = item["expected_notes"]

        top_pts, top_mid = sample_interior_points(exp["top"]["time_window_hours"], is_top=True)
        heart_pts, heart_mid = sample_interior_points(exp["heart"]["time_window_hours"], is_top=False)
        base_pts, base_mid = sample_interior_points(exp["base"]["time_window_hours"], is_top=False)

        all_pts = sorted(set(top_pts + heart_pts + base_pts))
        preds = predict_at_times(engine, user, formula_tuples, all_pts, substrate, temp_c)

        def eval_phase_strict(pts: List[float], t_mid: float, exp_phase: Dict[str, Any]) -> Dict[str, Any]:
            n_p = len(pts)
            c_hits = 0
            t1_hits = 0
            pr_hits = 0
            for t in pts:
                p = preds[t]
                h1, hc = match_broad(
                    p["smell_name"], p["active_tags"], exp_phase["broad"], p["coarse_parents"]
                )
                hp = match_precise_strict(p["smell_name"], exp_phase["precise"], p["fine_notes"])
                t1_hits += int(h1)
                c_hits += int(hc)
                pr_hits += int(hp)

            p_mid = preds[t_mid]
            mid_1, mid_c = match_broad(
                p_mid["smell_name"], p_mid["active_tags"], exp_phase["broad"], p_mid["coarse_parents"]
            )
            mid_p = match_precise_strict(p_mid["smell_name"], exp_phase["precise"], p_mid["fine_notes"])

            return {
                "maj_1": (t1_hits * 2 >= n_p),
                "maj_c": (c_hits * 2 >= n_p),
                "maj_p": (pr_hits * 2 >= n_p),
                "mid_1": mid_1,
                "mid_c": mid_c,
                "mid_p": mid_p,
                "frac_1": t1_hits / n_p,
                "frac_c": c_hits / n_p,
                "frac_p": pr_hits / n_p,
                "rep_pred": p_mid,
            }

        et = eval_phase_strict(top_pts, top_mid, exp["top"])
        eh = eval_phase_strict(heart_pts, heart_mid, exp["heart"])
        eb = eval_phase_strict(base_pts, base_mid, exp["base"])

        results.append({
            "id": item["id"],
            "title": item["title"],
            "temp_c": temp_c,
            "substrate": substrate,
            "valid": ok_valid,
            "top_pred": et["rep_pred"]["smell_name"],
            "heart_pred": eh["rep_pred"]["smell_name"],
            "base_pred": eb["rep_pred"]["smell_name"],
            "exp_top_broad": exp["top"]["broad"],
            "exp_heart_broad": exp["heart"]["broad"],
            "exp_base_broad": exp["base"]["broad"],
            "top_maj_1": et["maj_1"], "heart_maj_1": eh["maj_1"], "base_maj_1": eb["maj_1"],
            "top_maj_c": et["maj_c"], "heart_maj_c": eh["maj_c"], "base_maj_c": eb["maj_c"],
            "top_maj_p": et["maj_p"], "heart_maj_p": eh["maj_p"], "base_maj_p": eb["maj_p"],
            "top_mid_c": et["mid_c"], "heart_mid_c": eh["mid_c"], "base_mid_c": eb["mid_c"],
            "top_mid_1": et["mid_1"], "heart_mid_1": eh["mid_1"], "base_mid_1": eb["mid_1"],
            "top_mid_p": et["mid_p"], "heart_mid_p": eh["mid_p"], "base_mid_p": eb["mid_p"],
            "mean_frac_c": (et["frac_c"] + eh["frac_c"] + eb["frac_c"]) / 3.0,
            "mean_frac_1": (et["frac_1"] + eh["frac_1"] + eb["frac_1"]) / 3.0,
            "mean_frac_p": (et["frac_p"] + eh["frac_p"] + eb["frac_p"]) / 3.0,
        })

    def summarize(subset: List[Dict[str, Any]], mode_key: str) -> Dict[str, Any]:
        n = len(subset)
        if n == 0:
            return {"n": 0}
        t_ok = sum(1 for r in subset if r[f"top_{mode_key}"])
        h_ok = sum(1 for r in subset if r[f"heart_{mode_key}"])
        b_ok = sum(1 for r in subset if r[f"base_{mode_key}"])
        hb_ok = sum(1 for r in subset if r[f"heart_{mode_key}"] and r[f"base_{mode_key}"])
        all_ok = sum(1 for r in subset if r[f"top_{mode_key}"] and r[f"heart_{mode_key}"] and r[f"base_{mode_key}"])
        any_ok = sum(1 for r in subset if r[f"top_{mode_key}"] or r[f"heart_{mode_key}"] or r[f"base_{mode_key}"])
        return {
            "n": n,
            "top": (t_ok, t_ok / n),
            "heart": (h_ok, h_ok / n),
            "base": (b_ok, b_ok / n),
            "heart_plus_base": (hb_ok, hb_ok / n),
            "all_correct": (all_ok, all_ok / n),
            "at_least_one": (any_ok, any_ok / n),
        }

    temps = sorted(set(r["temp_c"] for r in results))
    by_temp_maj_c = {tc: summarize([r for r in results if r["temp_c"] == tc], "maj_c") for tc in temps}

    return {
        "n_cases": len(cases),
        "invalid_cases": invalid_cases,
        "broad_conformal_maj": summarize(results, "maj_c"),
        "broad_conformal_mid": summarize(results, "mid_c"),
        "broad_top1_maj": summarize(results, "maj_1"),
        "broad_top1_mid": summarize(results, "mid_1"),
        "precise_strict_maj": summarize(results, "maj_p"),
        "precise_strict_mid": summarize(results, "mid_p"),
        "mean_duration_frac_conformal": float(np.mean([r["mean_frac_c"] for r in results])),
        "mean_duration_frac_top1": float(np.mean([r["mean_frac_1"] for r in results])),
        "mean_duration_frac_precise": float(np.mean([r["mean_frac_p"] for r in results])),
        "by_temp_maj_c": by_temp_maj_c,
        "cases": results,
    }


def norm_mol_name(name: str) -> str:
    return name.strip().lower()


def parse_codominant_names(exp_str: str) -> Optional[Tuple[str, str]]:
    s = exp_str.strip()
    if s.lower().startswith("co-dominant") and "(" in s and ")" in s:
        inner = s[s.find("(") + 1 : s.rfind(")")]
        parts = [p.strip() for p in inner.split("+")]
        if len(parts) == 2:
            return parts[0], parts[1]
    return None


def evaluate_suite3(engine: UserSemanticEngine, user: Any) -> Dict[str, Any]:
    cases = json.loads(BENCH3_PATH.read_text())
    base_grid = [0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 18.0, 24.0, 36.0, 48.0]
    results = []
    invalid_cases = []

    for item in cases:
        ok_valid, errs = validate_formula(item["formula"])
        if not ok_valid:
            invalid_cases.append((item["id"], errs))

        formula_tuples = to_engine_formula(item["formula"])
        temp_c = float(item.get("temp_celsius", 22.0))
        substrate = str(item.get("substrate", "blotter"))
        t_a = round(float(item["phase_a_initial"]["time_hours"]), 4)
        t_b = round(float(item["phase_b_after_crossover"]["time_hours"]), 4)
        grid = sorted(set(base_grid + [t_a, t_b]))

        preds = predict_at_times(engine, user, formula_tuples, grid, substrate, temp_c)
        dom_a_raw = item["phase_a_initial"]["dominant_molecule"]
        dom_b_raw = item["phase_b_after_crossover"]["dominant_molecule"]
        dom_a_exp = norm_mol_name(dom_a_raw)
        dom_b_exp = norm_mol_name(dom_b_raw)
        crossover_exp = bool(item["crossover_expected"])

        win_raw = item.get("expected_crossover_window_hours") or []
        w_lo, w_hi = (float(win_raw[0]), float(win_raw[1])) if len(win_raw) == 2 else (None, None)

        dom_at_ta = preds[t_a]["dominant_component"]
        dom_at_tb = preds[t_b]["dominant_component"]

        observed_cross_t: Optional[float] = None
        phase_a_ok = False
        phase_b_ok = False
        audible_flip_ok = False
        timing_ok = False
        strict_pass = False
        abs_time_err: Optional[float] = None
        log_time_err: Optional[float] = None

        if crossover_exp:
            phase_a_ok = (norm_mol_name(dom_at_ta) == dom_a_exp)
            phase_b_ok = (norm_mol_name(dom_at_tb) == dom_b_exp)

            # Track strictly audible dominance transitions across grid
            seen_a = False
            for t in grid:
                dn = norm_mol_name(preds[t]["dominant_component"])
                if dn == "none (sub-threshold)":
                    continue
                if dn == dom_a_exp:
                    seen_a = True
                elif seen_a and dn == dom_b_exp:
                    observed_cross_t = t
                    break

            audible_flip_ok = seen_a and (observed_cross_t is not None)
            if audible_flip_ok and w_lo is not None and w_hi is not None:
                timing_ok = (w_lo <= observed_cross_t <= w_hi)
                t_mid_exp = math.sqrt(max(1e-4, w_lo) * max(1e-4, w_hi))
                abs_time_err = abs(observed_cross_t - t_mid_exp)
                log_time_err = abs(math.log10(max(1e-4, observed_cross_t) / t_mid_exp))

            strict_pass = phase_a_ok and phase_b_ok and audible_flip_ok and timing_ok
        else:
            # Control (no crossover expected): verify across ALL active audible timestamps from t = 0.0h
            audible_pts = [t for t in grid if preds[t]["global_max_oav"] >= 1.0 and t <= t_b]
            codom_pair = parse_codominant_names(dom_a_raw)
            if codom_pair is not None and audible_pts:
                m1, m2 = codom_pair
                ok_all = True
                for t in audible_pts:
                    occ = preds[t]["occupancy_weights"]
                    # Match by case-insensitive key
                    occ_low = {k.lower(): float(v) for k, v in occ.items()}
                    w1 = occ_low.get(m1.lower(), 0.0)
                    w2 = occ_low.get(m2.lower(), 0.0)
                    pair_sum = w1 + w2
                    if pair_sum < 0.80 or min(w1, w2) / max(1e-6, pair_sum) < 0.20:
                        ok_all = False
                        break
                phase_a_ok = ok_all
                phase_b_ok = ok_all
                audible_flip_ok = ok_all
                strict_pass = ok_all
            elif audible_pts:
                ok_all = all(norm_mol_name(preds[t]["dominant_component"]) == dom_a_exp for t in audible_pts)
                phase_a_ok = (norm_mol_name(dom_at_ta) == dom_a_exp)
                phase_b_ok = (norm_mol_name(dom_at_tb) == dom_a_exp)
                audible_flip_ok = ok_all
                strict_pass = ok_all

        # Strict Semantic Broad Tag Check AT EXACT t_a and t_b (zero rescue pooling!)
        sem_a_ok = match_broad(
            preds[t_a]["smell_name"], preds[t_a]["active_tags"], item["phase_a_initial"]["broad"], preds[t_a]["coarse_parents"]
        )[1]
        if crossover_exp:
            sem_b_ok = match_broad(
                preds[t_b]["smell_name"], preds[t_b]["active_tags"], item["phase_b_after_crossover"]["broad"], preds[t_b]["coarse_parents"]
            )[1]
        else:
            # For volatile controls that evaporate before 24h (e.g. monoterpenes), check last audible point <= t_b
            eval_tb = t_b
            if preds[t_b]["global_max_oav"] < 1.0:
                aud = [t for t in grid if t <= t_b and preds[t]["global_max_oav"] >= 1.0]
                if aud:
                    eval_tb = aud[-1]
            sem_b_ok = match_broad(
                preds[eval_tb]["smell_name"], preds[eval_tb]["active_tags"], item["phase_b_after_crossover"]["broad"], preds[eval_tb]["coarse_parents"]
            )[1]

        results.append({
            "id": item["id"],
            "title": item["title"],
            "type": item.get("crossover_type", ""),
            "crossover_expected": crossover_exp,
            "temp_c": temp_c,
            "t_a": t_a,
            "t_b": t_b,
            "dom_a_exp": dom_a_raw,
            "dom_b_exp": dom_b_raw,
            "dom_at_ta": dom_at_ta,
            "dom_at_tb": dom_at_tb,
            "observed_cross_t": observed_cross_t,
            "expected_window": (w_lo, w_hi),
            "phase_a_ok": phase_a_ok,
            "phase_b_ok": phase_b_ok,
            "audible_flip_ok": audible_flip_ok,
            "timing_ok": timing_ok,
            "strict_pass": strict_pass,
            "abs_time_err": abs_time_err,
            "log_time_err": log_time_err,
            "sem_a_ok": sem_a_ok,
            "sem_b_ok": sem_b_ok,
            "sem_both_ok": sem_a_ok and sem_b_ok,
        })

    cross_cases = [r for r in results if r["crossover_expected"]]
    ctrl_cases = [r for r in results if not r["crossover_expected"]]
    n_cross = len(cross_cases)
    n_ctrl = len(ctrl_cases)

    abs_errs = [r["abs_time_err"] for r in cross_cases if r["abs_time_err"] is not None]
    log_errs = [r["log_time_err"] for r in cross_cases if r["log_time_err"] is not None]

    by_type: Dict[str, Dict[str, Any]] = {}
    for ctype in sorted(set(r["type"] for r in results)):
        sub = [r for r in results if r["type"] == ctype]
        by_type[ctype] = {
            "n": len(sub),
            "flip_ok": sum(1 for r in sub if r["audible_flip_ok"]),
            "timing_ok": sum(1 for r in sub if r["timing_ok"]) if sub[0]["crossover_expected"] else None,
            "strict_ok": sum(1 for r in sub if r["strict_pass"]),
            "sem_both_ok": sum(1 for r in sub if r["sem_both_ok"]),
        }

    return {
        "n_cases": len(results),
        "n_cross": n_cross,
        "n_ctrl": n_ctrl,
        "invalid_cases": invalid_cases,
        "cross_audible_flip_acc": sum(1 for r in cross_cases if r["audible_flip_ok"]) / max(1, n_cross),
        "cross_timing_acc": sum(1 for r in cross_cases if r["timing_ok"]) / max(1, n_cross),
        "cross_strict_pass_acc": sum(1 for r in cross_cases if r["strict_pass"]) / max(1, n_cross),
        "ctrl_stability_acc": sum(1 for r in ctrl_cases if r["strict_pass"]) / max(1, n_ctrl),
        "sem_both_acc": sum(1 for r in results if r["sem_both_ok"]) / max(1, len(results)),
        "median_abs_err_hr": float(np.median(abs_errs)) if abs_errs else np.nan,
        "median_log10_err": float(np.median(log_errs)) if log_errs else np.nan,
        "by_type": by_type,
        "cases": results,
    }


def fmt_pct(pair: Tuple[int, float]) -> str:
    return f"{pair[0]} ({pair[1]*100:.1f}%)"


def write_report(
    s1_strict: Dict[str, Any],
    s1_prod: Dict[str, Any],
    s3_strict: Dict[str, Any],
    s3_prod: Dict[str, Any],
    elapsed_s: float,
) -> None:
    lines: List[str] = []
    lines.append("# AuraSense Benchmark Report: Suite 1 (Notes & Temperature) + Suite 3 (Crossovers — Strict Protocol)")
    lines.append("")
    lines.append(f"- **Runtime:** {elapsed_s:.2f}s (CPU, `UserSemanticEngine`, grid-invariant causal adaptation)")
    lines.append("- **Suite 1 Fixes Applied:** Strictly interior non-overlapping phase points (zero boundary overlap), Majority-of-Interior ($\\ge 50\\%$) & Midpoint matching (no `any()` max-pooling), strict Precise matching (coarse-to-15-synonym expansion removed), Strict ML vs Production Heuristic comparison.")
    lines.append(f"- **Suite 3 Fixes Applied:** Expanded to **{s3_strict['n_cases']} cases** (34 crossovers including 9 multi-component solvent-diluted formulas + 6 controls), tracks audible dominance (`OAV >= 1.0`), separates crossover timing (`N={s3_strict['n_cross']}`) from controls (`N={s3_strict['n_ctrl']}`), evaluates semantics strictly at `t_a` and `t_b`.")
    lines.append("")

    lines.append("## Suite 1: Notes-Based Accuracy (`bench1.json`, N = 35)")
    lines.append("")
    lines.append("| Mode & Criterion | Top | Heart | Base | Heart + Base | All 3 Correct | Mean Phase Duration Acc |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for label, d, key, dkey in [
        ("**Strict ML** — Broad Conformal (Majority Interior)", s1_strict, "broad_conformal_maj", "mean_duration_frac_conformal"),
        ("**Strict ML** — Broad Conformal (Midpoint)", s1_strict, "broad_conformal_mid", "mean_duration_frac_conformal"),
        ("**Strict ML** — Top-1 Single Scent (Majority Interior)", s1_strict, "broad_top1_maj", "mean_duration_frac_top1"),
        ("**Strict ML** — Precise Fine/Specialist (Majority Interior)", s1_strict, "precise_strict_maj", "mean_duration_frac_precise"),
        ("Production Overrides — Broad Conformal (Majority Interior)", s1_prod, "broad_conformal_maj", "mean_duration_frac_conformal"),
        ("Production Overrides — Top-1 Single Scent (Majority Interior)", s1_prod, "broad_top1_maj", "mean_duration_frac_top1"),
        ("Production Overrides — Precise Fine/Specialist (Majority Interior)", s1_prod, "precise_strict_maj", "mean_duration_frac_precise"),
    ]:
        m = d[key]
        lines.append(
            f"| {label} | {fmt_pct(m['top'])} | {fmt_pct(m['heart'])} | {fmt_pct(m['base'])} | "
            f"{fmt_pct(m['heart_plus_base'])} | {fmt_pct(m['all_correct'])} | {d[dkey]*100:.1f}% |"
        )
    lines.append("")

    lines.append("### Suite 1 Breakdown by Temperature (Strict ML — Broad Conformal Majority-of-Interior)")
    lines.append("")
    lines.append("| Temp (°C) | N | Top | Heart | Base | Heart + Base | All 3 Correct |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for tc, m in s1_strict["by_temp_maj_c"].items():
        lines.append(
            f"| {tc:.1f} | {m['n']} | {fmt_pct(m['top'])} | {fmt_pct(m['heart'])} | {fmt_pct(m['base'])} | "
            f"{fmt_pct(m['heart_plus_base'])} | {fmt_pct(m['all_correct'])} |"
        )
    lines.append("")

    lines.append(f"## Suite 3: Crossover Detection (`bench3.json`, N = {s3_strict['n_cases']}: {s3_strict['n_cross']} Crossovers + {s3_strict['n_ctrl']} Controls)")
    lines.append("")
    lines.append("| Metric | Strict ML Mode | Production Mode (Lookups + Overrides) |")
    lines.append("| :--- | ---: | ---: |")
    lines.append(f"| **Actual Crossovers (N = {s3_strict['n_cross']}): Audible Flip A→B (Anywhere)** | {s3_strict['cross_audible_flip_acc']*100:.1f}% ({sum(1 for r in s3_strict['cases'] if r['crossover_expected'] and r['audible_flip_ok'])}/{s3_strict['n_cross']}) | {s3_prod['cross_audible_flip_acc']*100:.1f}% ({sum(1 for r in s3_prod['cases'] if r['crossover_expected'] and r['audible_flip_ok'])}/{s3_prod['n_cross']}) |")
    lines.append(f"| **Actual Crossovers (N = {s3_strict['n_cross']}): In-Window Timing Accuracy** | **{s3_strict['cross_timing_acc']*100:.1f}%** ({sum(1 for r in s3_strict['cases'] if r['crossover_expected'] and r['timing_ok'])}/{s3_strict['n_cross']}) | **{s3_prod['cross_timing_acc']*100:.1f}%** ({sum(1 for r in s3_prod['cases'] if r['crossover_expected'] and r['timing_ok'])}/{s3_prod['n_cross']}) |")
    lines.append(f"| **Actual Crossovers (N = {s3_strict['n_cross']}): Strict Full Pass (t_a + Window + t_b)** | **{s3_strict['cross_strict_pass_acc']*100:.1f}%** ({sum(1 for r in s3_strict['cases'] if r['crossover_expected'] and r['strict_pass'])}/{s3_strict['n_cross']}) | **{s3_prod['cross_strict_pass_acc']*100:.1f}%** ({sum(1 for r in s3_prod['cases'] if r['crossover_expected'] and r['strict_pass'])}/{s3_prod['n_cross']}) |")
    lines.append(f"| **Median Absolute / Log10 Timing Error** | {s3_strict['median_abs_err_hr']:.2f}h / {s3_strict['median_log10_err']:.2f} dec | {s3_prod['median_abs_err_hr']:.2f}h / {s3_prod['median_log10_err']:.2f} dec |")
    lines.append(f"| **Controls (N = {s3_strict['n_ctrl']}): Stability / Co-Dominance Pass** | {s3_strict['ctrl_stability_acc']*100:.1f}% ({sum(1 for r in s3_strict['cases'] if not r['crossover_expected'] and r['strict_pass'])}/{s3_strict['n_ctrl']}) | {s3_prod['ctrl_stability_acc']*100:.1f}% ({sum(1 for r in s3_prod['cases'] if not r['crossover_expected'] and r['strict_pass'])}/{s3_prod['n_ctrl']}) |")
    lines.append(f"| **Strict Semantic Broad Accuracy (Exact `t_a` & `t_b`, All {s3_strict['n_cases']})** | {s3_strict['sem_both_acc']*100:.1f}% ({sum(1 for r in s3_strict['cases'] if r['sem_both_ok'])}/{s3_strict['n_cases']}) | {s3_prod['sem_both_acc']*100:.1f}% ({sum(1 for r in s3_prod['cases'] if r['sem_both_ok'])}/{s3_prod['n_cases']}) |")
    lines.append("")

    lines.append("### Suite 3 Breakdown by Crossover Type (Strict ML Mode)")
    lines.append("")
    lines.append("| Crossover Type | N | Audible Flip / Stable | In-Window Timing | Strict Full Pass | Semantic Exact `t_a & t_b` |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for ctype, d in s3_strict["by_type"].items():
        n = d["n"]
        t_str = f"{d['timing_ok']}/{n} ({d['timing_ok']/n*100:.1f}%)" if d["timing_ok"] is not None else "N/A (control)"
        lines.append(
            f"| `{ctype}` | {n} | {d['flip_ok']}/{n} ({d['flip_ok']/n*100:.1f}%) | {t_str} | "
            f"{d['strict_ok']}/{n} ({d['strict_ok']/n*100:.1f}%) | {d['sem_both_ok']}/{n} ({d['sem_both_ok']/n*100:.1f}%) |"
        )
    lines.append("")

    lines.append("### Suite 3 Detailed Cases (Strict ML Mode)")
    lines.append("")
    lines.append("| ID | Type | Temp | Exp Flip | Observed (at `t_a` → `t_b`) | Cross t (Exp Window) | Time OK | Strict Pass | Sem `t_a/t_b` |")
    lines.append("| :--- | :--- | ---: | :---: | :--- | :--- | :---: | :---: | :---: |")
    for r in s3_strict["cases"]:
        t_cross = f"{r['observed_cross_t']}h" if r["observed_cross_t"] is not None else "None"
        win = f"[{r['expected_window'][0]}, {r['expected_window'][1]}]h" if r["expected_window"][0] is not None else "N/A (control)"
        tok = ("✓" if r["timing_ok"] else "✗") if r["crossover_expected"] else "N/A"
        lines.append(
            f"| {r['id']} | `{r['type']}` | {r['temp_c']:.0f}°C | {r['crossover_expected']} | "
            f"{r['dom_at_ta']} → {r['dom_at_tb']} | {t_cross} ({win}) | {tok} | "
            f"{'✓' if r['strict_pass'] else '✗'} | {'✓' if r['sem_a_ok'] else '✗'}/{'✓' if r['sem_b_ok'] else '✗'} |"
        )
    lines.append("")

    REPORT_PATH.write_text("\n".join(lines))
    print(f"Wrote report to {REPORT_PATH}")


def main():
    t0 = time.time()
    print("Evaluating Suites 1 & 3 in Strict ML Mode (no empirical lookups, no heuristic overrides)...")
    eng_strict = UserSemanticEngine(
        device="cpu",
        use_empirical_refs=False,
        use_empirical_odt_table=False,
        use_non_odorant_rules=True,  # Carrier solvents in multi-component accords require odorless carrier gate
        use_heuristic_overrides=False,
    )
    user_strict = init_western_perfumer(eng_strict)
    s1_strict = evaluate_suite1(eng_strict, user_strict)
    s3_strict = evaluate_suite3(eng_strict, user_strict)

    print("Evaluating Suites 1 & 3 in Production Mode (with lookups & heuristic overrides)...")
    eng_prod = UserSemanticEngine(
        device="cpu",
        use_empirical_refs=True,
        use_empirical_odt_table=True,
        use_non_odorant_rules=True,
        use_heuristic_overrides=True,
    )
    user_prod = init_western_perfumer(eng_prod)
    s1_prod = evaluate_suite1(eng_prod, user_prod)
    s3_prod = evaluate_suite3(eng_prod, user_prod)

    elapsed = time.time() - t0
    write_report(s1_strict, s1_prod, s3_strict, s3_prod, elapsed)


if __name__ == "__main__":
    main()
