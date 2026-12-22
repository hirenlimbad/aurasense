#!/usr/bin/env python3
"""
Calibrate Stage 1 ODE Strip Retention Against Real TGSC/Arctander Persistence (t_OAV<1)
========================================================================================
Fits the global Stage 1 blotter mass-transfer parameters:
  - porous_matrix_eta
  - blotter_m_mono_scale
  - k_m_scale (global convective / air-velocity mass-transfer scale)

against experimental TGSC / Arctander smelling-strip persistence times (TGSC_50)
using 5-fold Bemis-Murcko scaffold-disjoint CV, and saves to:
  v3_stage1/physics/strip_persistence_params.json
"""

from __future__ import annotations

import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from v3_stage1.physics.escape_ode import EscapeODEEngine
from v3_stage1.physics.stage1_simulator import Stage1MasterSimulator
from v3_stage1.tests.benchmark_50_tgsc_and_carriers import TGSC_50
from v3_stage3.models.odour_thresholds import get_odor_detection_threshold

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CalibrateStripPersistence")

OUT_JSON = Path(__file__).resolve().parent / "strip_persistence_params.json"
EVAL_GRID = [
    0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 18.0, 24.0,
    36.0, 48.0, 72.0, 96.0, 144.0, 240.0, 360.0, 500.0,
]


def _predict_t_oav_lt_1(
    sim: Stage1MasterSimulator,
    ode_engine: EscapeODEEngine,
    comp: Dict[str, Any],
    odt: float,
    dt_seconds: float = 60.0,
) -> float:
    """Computes t_{OAV<1} (hours) on a blotter strip for a pure component."""
    res = ode_engine.simulate_trajectory(
        [comp],
        substrate="blotter",
        total_time_hours=500.0,
        eval_time_hours=EVAL_GRID,
        dt_seconds=dt_seconds,
    )
    snaps = res["snapshots"]
    prev_t = 0.0
    prev_delta = None
    for t_hr in EVAL_GRID:
        st = snaps[t_hr]["components"][comp["name"]]
        emis_ug_s = max(0.0, float(st["emission_rate_ug_s"]))
        if emis_ug_s <= 1e-18:
            log_c = -18.0
        else:
            log_c = math.log10(emis_ug_s * comp["k_air_to_mucus"])
        delta = log_c - odt
        if delta < 0.0:
            if prev_delta is None or prev_delta <= 0.0:
                return max(0.05, t_hr)
            frac = prev_delta / max(1e-9, prev_delta - delta)
            return max(0.05, prev_t + frac * (t_hr - prev_t))
        prev_t = t_hr
        prev_delta = delta
    return 500.0


def _eval_subset(
    sim: Stage1MasterSimulator,
    items: List[Tuple[str, Dict[str, Any], float, float, str]],
    params: Tuple[float, float, float],
    dt_seconds: float = 60.0,
) -> Tuple[float, float, Dict[str, float]]:
    eta, m_mono, k_m_sc = params
    ode = EscapeODEEngine(porous_matrix_eta=eta, blotter_m_mono_scale=m_mono, k_m_scale=k_m_sc)
    preds, tgts = [], []
    by_name: Dict[str, float] = {}
    for name, comp, odt, t_tgsc, _ in items:
        t_pred = _predict_t_oav_lt_1(sim, ode, comp, odt, dt_seconds=dt_seconds)
        preds.append(t_pred)
        tgts.append(t_tgsc)
        by_name[name] = t_pred
    log_err = np.log10(np.maximum(0.05, preds)) - np.log10(np.maximum(0.05, tgts))
    rmse = float(np.sqrt(np.mean(log_err ** 2)))
    rho = float(spearmanr(tgts, preds)[0])
    return rmse, rho, by_name


def _fit_subset(
    sim: Stage1MasterSimulator,
    train_items: List[Tuple[str, Dict[str, Any], float, float, str]],
) -> Tuple[float, float, float]:
    # Coarse grid over (eta, m_mono, k_m_scale) then Nelder-Mead refinement
    grid = [
        (eta, mm, km)
        for eta in (0.18, 0.30, 0.45, 0.65)
        for mm in (0.09, 0.16, 0.24)
        for km in (0.35, 0.55, 0.85)
    ]
    best_p = (0.78, 0.09, 1.0)
    best_loss = float("inf")
    for p in grid:
        rmse, rho, _ = _eval_subset(sim, train_items, p, dt_seconds=120.0)
        loss = rmse - 0.15 * rho
        if loss < best_loss:
            best_loss = loss
            best_p = p

    bounds = [(0.10, 0.90), (0.04, 0.35), (0.15, 1.50)]

    def _obj(x: np.ndarray) -> float:
        xc = tuple(float(np.clip(x[i], bounds[i][0], bounds[i][1])) for i in range(3))
        rmse, rho, _ = _eval_subset(sim, train_items, xc, dt_seconds=60.0)
        return rmse - 0.15 * rho

    res = minimize(_obj, np.array(best_p, dtype=np.float64), method="Nelder-Mead", options={"maxiter": 25, "xatol": 0.02, "fatol": 0.01})
    return tuple(float(np.clip(res.x[i], bounds[i][0], bounds[i][1])) for i in range(3))


def main() -> None:
    sim = Stage1MasterSimulator()
    items: List[Tuple[str, Dict[str, Any], float, float, str]] = []
    for name, smi, lit_hr, _ in TGSC_50:
        props = sim.featurize_single_molecule(smi)
        comp = {
            "id": name,
            "name": name,
            "smiles": smi,
            "initial_fraction": 1.0,
            "mw": props["mw"],
            "p_vap_mmhg": props["p_vap_mmhg"],
            "bp_celsius": props["bp_celsius"],
            "abraham_a": props["abraham_a"],
            "abraham_b": props["abraham_b"],
            "log_koa": props["log_koa"],
            "fsg_vol": props["fsg_vol"],
            "dipole_debye": props.get("dipole_debye", 0.0),
            "is_carboxylic_acid": props.get("is_carboxylic_acid", False),
            "fsp3": props.get("fsp3", 0.5),
            "k_deg": props.get("k_deg", 0.0),
            "k_air_to_mucus": props.get("k_air_to_mucus", 1.0),
        }
        phys = {
            "log_vp_mmhg": props["log_vp_mmhg"],
            "log_koa": props["log_koa"],
            "abraham_a": props["abraham_a"],
            "abraham_b": props["abraham_b"],
        }
        odt = get_odor_detection_threshold(name, smiles=smi, phys_props=phys)
        mol = Chem.MolFromSmiles(smi)
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) if mol is not None else smi
        scaf = scaf if scaf else smi
        items.append((name, comp, float(odt), float(lit_hr), scaf))

    base_p = (0.78, 0.09, 1.0)
    base_rmse, base_rho, base_by_name = _eval_subset(sim, items, base_p, dt_seconds=30.0)
    logger.info(
        f"Baseline (eta=0.78, m_mono=0.09, k_m_scale=1.00): log10-RMSE={base_rmse:.4f}, "
        f"Spearman rho={base_rho:.4f}, (R)-Limonene t_OAV<1={base_by_name.get('(R)-Limonene', 0):.3f}h"
    )

    # 5-Fold Bemis-Murcko Scaffold-Disjoint CV
    scaffolds = np.array([it[4] for it in items])
    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros(len(items), dtype=np.float64)
    tgts = np.array([it[3] for it in items], dtype=np.float64)
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(items, tgts, scaffolds)):
        tr_sub = [items[i] for i in tr_idx]
        va_sub = [items[i] for i in va_idx]
        p_fold = _fit_subset(sim, tr_sub)
        _, _, va_map = _eval_subset(sim, va_sub, p_fold, dt_seconds=30.0)
        for i in va_idx:
            oof_preds[i] = va_map[items[i][0]]
        logger.info(f"  Fold {fold + 1}/5 fitted params: eta={p_fold[0]:.3f}, m_mono={p_fold[1]:.3f}, k_m_scale={p_fold[2]:.3f}")

    oof_rmse = float(np.sqrt(np.mean((np.log10(np.maximum(0.05, oof_preds)) - np.log10(tgts)) ** 2)))
    oof_rho = float(spearmanr(tgts, oof_preds)[0])
    logger.info(f"5-Fold Scaffold-Disjoint CV OOF: log10-RMSE={oof_rmse:.4f} (vs {base_rmse:.4f}), Spearman rho={oof_rho:.4f} (vs {base_rho:.4f})")

    # Fit final global parameters on all TGSC_50
    final_p = _fit_subset(sim, items)
    fin_rmse, fin_rho, fin_by_name = _eval_subset(sim, items, final_p, dt_seconds=10.0)
    logger.info(
        f"Final Fitted (dt=10s): eta={final_p[0]:.4f}, m_mono={final_p[1]:.4f}, k_m_scale={final_p[2]:.4f} | "
        f"log10-RMSE={fin_rmse:.4f}, rho={fin_rho:.4f}, (R)-Limonene t_OAV<1={fin_by_name.get('(R)-Limonene', 0):.3f}h"
    )

    out = {
        "porous_matrix_eta": round(final_p[0], 4),
        "blotter_m_mono_scale": round(final_p[1], 4),
        "k_m_scale": round(final_p[2], 4),
        "metrics": {
            "baseline_log10_rmse": round(base_rmse, 4),
            "baseline_spearman_rho": round(base_rho, 4),
            "baseline_limonene_t_oav_lt_1_hr": round(base_by_name.get("(R)-Limonene", 0.0), 3),
            "oof_cv5_log10_rmse": round(oof_rmse, 4),
            "oof_cv5_spearman_rho": round(oof_rho, 4),
            "final_log10_rmse": round(fin_rmse, 4),
            "final_spearman_rho": round(fin_rho, 4),
            "final_limonene_t_oav_lt_1_hr": round(fin_by_name.get("(R)-Limonene", 0.0), 3),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    logger.info(f"Saved calibrated strip persistence parameters to {OUT_JSON}")


if __name__ == "__main__":
    main()
