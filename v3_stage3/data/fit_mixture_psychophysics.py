#!/usr/bin/env python3
"""
Prior-Free Mixture Psychophysics Calibration (Snitz 2013 & Ravia 2020)
======================================================================
Fits the biophysical mixture interaction parameters:
  - stevens_base, stevens_steric (MW-dependent Stevens' power-law exponents)
  - mask_base, mask_cos, mask_floor (vector-cosine receptor masking matrix)
  - w_mix (weight of holistic Stage 2 z_mix_white vs. pooled z_comp_white)

Evaluates out-of-fold stimulus-disjoint CV on Snitz et al. (2013) and Ravia et al. (2020)
human mixture similarity ratings (completely independent of catalog priors) and saves to:
  v3_stage3/data/mixture_psychophysics_params.json
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pyrfume
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import stats
from scipy.optimize import minimize

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from v3_stage3.models.odour_thresholds import get_odor_detection_threshold
from v3_stage3.models.user_semantic_engine import UserSemanticEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FitMixturePsychophysics")

CACHE_PATH = PROJECT_ROOT / "benchmarks" / "cache" / "snitz_ravia_psychophysics_raw.pt"
OUT_JSON = PROJECT_ROOT / "v3_stage3" / "data" / "mixture_psychophysics_params.json"

DEFAULT_PARAMS = {
    "stevens_base": 0.68,
    "stevens_steric": 0.18,
    "s_half_base": 1200.0,
    "mask_base": 0.55,
    "mask_cos": 0.45,
    "mask_floor": 0.25,
    "w_mix": 0.25,
}


def _extract_stimulus_raw(engine: UserSemanticEngine, smiles_list: List[str]) -> Dict[str, Any]:
    """Extracts parameter-independent Stage 1 + Stage 2 tensors at t=0 for a mixture."""
    formula = [(f"comp_{k}", 1.0 / len(smiles_list), smi) for k, smi in enumerate(smiles_list)]
    comp_smiles = [smi for _, _, smi in formula]
    sim_res = engine.sim.simulate_formula(
        [(n, r, s) for n, r, s in formula],
        time_points_hours=[0.0],
        substrate="blotter",
    )
    snap = sim_res["snapshots"][0.0]

    s_list, comp_odts, comp_steric, oav_arr = [], [], [], []
    b_list = [snap["components"][name]["nature_behavior_state_vector"] for name, _, _ in formula]

    for idx, (name, _, smi) in enumerate(formula):
        s_vec = engine.featurizer.featurize_smiles(smi)
        s_list.append(torch.from_numpy(s_vec).float())
        mol_i = Chem.MolFromSmiles(smi)
        mw_i = float(Descriptors.MolWt(mol_i)) if mol_i is not None else 150.0
        comp_steric.append(float(np.clip((mw_i - 120.0) / 140.0, 0.0, 1.0)))

        c_st = snap["components"][name]
        phys_props = {
            "log_vp_mmhg": float(c_st.get("log_vp_mmhg", 0.0)),
            "log_koa": float(c_st.get("log_koa", 4.0)),
            "abraham_a": float(c_st.get("abraham_a", 0.0)),
            "abraham_b": float(c_st.get("abraham_b", 0.3)),
        }
        odt_i = get_odor_detection_threshold(name, smiles=smi, phys_props=phys_props)
        comp_odts.append(odt_i)
        oav_arr.append(10.0 ** (float(c_st["mucus_log10_c"]) - odt_i))

    s_tensor = torch.stack(s_list, dim=0).unsqueeze(0).to(engine.device)
    b_tensor = torch.tensor([b_list], dtype=torch.float32, device=engine.device)
    mask = torch.ones((1, len(formula)), dtype=torch.bool, device=engine.device)

    with torch.no_grad():
        out = engine.stage2_model.encode_formula(s_tensor, b_tensor, mask, smiles=[comp_smiles])
        out_single = engine.stage2_model.encode_single_odorant(
            s_tensor.squeeze(0), b_tensor.squeeze(0), smiles=comp_smiles
        )

    z_mix_white = engine.whiten_vector(out["z_manifold_norm"][0]).cpu().numpy().astype(np.float32)
    z_single_white = engine.whiten_vector(out_single["z_manifold_norm"]).cpu().numpy().astype(np.float32)
    z_mat = z_single_white / (np.linalg.norm(z_single_white, axis=-1, keepdims=True) + 1e-8)
    cos_mat = np.clip(z_mat @ z_mat.T, 0.0, 1.0).astype(np.float32)

    return {
        "z_mix_white": z_mix_white,
        "z_single_white": z_single_white,
        "cos_mat": cos_mat,
        "oav_arr": np.array(oav_arr, dtype=np.float64),
        "comp_steric": np.array(comp_steric, dtype=np.float64),
    }


def _load_or_build_dataset() -> Tuple[Dict[str, Dict[str, Any]], List[Tuple[str, str, float]], List[Tuple[str, str, float]]]:
    if CACHE_PATH.exists():
        data = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
        if len(data.get("ravia_pairs", [])) > 0:
            logger.info(
                f"Loaded cached psychophysics raw tensors: {len(data['stimuli'])} stimuli, "
                f"{len(data['snitz_pairs'])} Snitz pairs, {len(data['ravia_pairs'])} Ravia pairs."
            )
            return data["stimuli"], data["snitz_pairs"], data["ravia_pairs"]
        stimuli = data.get("stimuli", {})
        snitz_pairs = data.get("snitz_pairs", [])
    else:
        stimuli = {}
        snitz_pairs = []

    engine = UserSemanticEngine(device="cpu")

    # 1. Snitz 2013 (skip if already cached)
    if not snitz_pairs:
        m_s = pyrfume.load_data("snitz_2013/molecules.csv")
        b_s = pyrfume.load_data("snitz_2013/behavior.csv")
        cid2smi_s = {}
        for cid, row in m_s.iterrows():
            s = row.get("IsomericSMILES")
            if isinstance(s, str):
                try:
                    cid2smi_s[int(cid)] = Chem.CanonSmiles(s)
                except Exception:
                    pass

        unique_s = sorted(set(b_s["StimulusA"].astype(str).tolist() + b_s["StimulusB"].astype(str).tolist()))
        logger.info(f"Extracting {len(unique_s)} Snitz 2013 stimuli...")
        t0 = time.time()
        for i, stim_str in enumerate(unique_s):
            cids = [int(c.strip()) for c in stim_str.split(",") if c.strip().isdigit()]
            smis = [cid2smi_s[c] for c in cids if c in cid2smi_s]
            if smis:
                stimuli[f"snitz:{stim_str}"] = _extract_stimulus_raw(engine, smis)
            if (i + 1) % 25 == 0 or (i + 1) == len(unique_s):
                logger.info(f"  Snitz {i + 1}/{len(unique_s)} ({time.time() - t0:.1f}s)")

        for _, row in b_s.iterrows():
            ka = f"snitz:{row['StimulusA']}"
            kb = f"snitz:{row['StimulusB']}"
            if ka in stimuli and kb in stimuli:
                snitz_pairs.append((ka, kb, float(row["Similarity"])))

    # 2. Ravia 2020 (with local cache fallback in v3_stage2/data/pyrfume_cache/ravia_2020)
    import pandas as pd
    ravia_cache_dir = PROJECT_ROOT / "v3_stage2" / "data" / "pyrfume_cache" / "ravia_2020"
    if (ravia_cache_dir / "molecules.csv").exists():
        m_r = pd.read_csv(ravia_cache_dir / "molecules.csv", index_col=0)
        s_r = pd.read_csv(ravia_cache_dir / "stimuli.csv", index_col=0)
        b2_r = pd.read_csv(ravia_cache_dir / "behavior_2.csv", index_col=0)
    else:
        m_r = pyrfume.load_data("ravia_2020/molecules.csv")
        s_r = pyrfume.load_data("ravia_2020/stimuli.csv")
        b2_r = pyrfume.load_data("ravia_2020/behavior_2.csv")
        ravia_cache_dir.mkdir(parents=True, exist_ok=True)
        m_r.to_csv(ravia_cache_dir / "molecules.csv")
        s_r.to_csv(ravia_cache_dir / "stimuli.csv")
        b2_r.to_csv(ravia_cache_dir / "behavior_2.csv")

    cid2smi_r = {}
    for cid in s_r["CID"].dropna():
        for c_item in str(cid).replace(";", ",").split(","):
            if c_item.strip().isdigit():
                c_int = int(c_item.strip())
                if c_int in m_r.index and c_int not in cid2smi_r:
                    row = m_r.loc[c_int]
                    smi_raw = row["IsomericSMILES"] if isinstance(row, pd.Series) else row["IsomericSMILES"].iloc[0]
                    try:
                        cid2smi_r[c_int] = Chem.CanonSmiles(str(smi_raw))
                    except Exception:
                        pass

    ravia_pairs: List[Tuple[str, str, float]] = []
    unique_r = sorted(set(b2_r.index.tolist() + b2_r["Stimulus 2"].tolist()))
    logger.info(f"Extracting {len(unique_r)} Ravia 2020 stimuli...")
    t0 = time.time()
    for i, sid in enumerate(unique_r):
        if sid in s_r.index:
            c_str = str(s_r.loc[sid, "CID"]).replace(";", ",")
            cids = [int(c.strip()) for c in c_str.split(",") if c.strip().isdigit()]
            smis = [cid2smi_r[c] for c in cids if c in cid2smi_r]
            if smis:
                stimuli[f"ravia:{int(sid)}"] = _extract_stimulus_raw(engine, smis)
        if (i + 1) % 25 == 0 or (i + 1) == len(unique_r):
            logger.info(f"  Ravia {i + 1}/{len(unique_r)} ({time.time() - t0:.1f}s)")

    for stim1, row in b2_r.iterrows():
        ka = f"ravia:{int(stim1)}"
        kb = f"ravia:{int(row['Stimulus 2'])}"
        if ka in stimuli and kb in stimuli:
            ravia_pairs.append((ka, kb, float(row["RatedSimilarity"])))

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"stimuli": stimuli, "snitz_pairs": snitz_pairs, "ravia_pairs": ravia_pairs}, CACHE_PATH)
    logger.info(f"Saved psychophysics raw cache to {CACHE_PATH}")
    return stimuli, snitz_pairs, ravia_pairs


def _pool_vector(raw: Dict[str, Any], params: np.ndarray) -> np.ndarray:
    stevens_base, stevens_steric, mask_base, mask_cos, mask_floor, w_mix = params
    oav_arr = raw["oav_arr"]
    comp_steric = raw["comp_steric"]
    n_f = len(oav_arr)

    stevens_exps = np.clip(stevens_base - stevens_steric * comp_steric, 0.35, 0.85)
    raw_stevens = np.where(oav_arr >= 1.0, np.maximum(0.0, oav_arr - 0.5) ** stevens_exps, 0.0)
    if float(np.sum(raw_stevens)) <= 1e-12:
        raw_stevens = np.maximum(1e-9, oav_arr) ** stevens_exps

    intensities = raw_stevens
    mask_mat = mask_base + mask_cos * raw["cos_mat"]
    i_share = intensities / max(1e-12, float(np.sum(intensities)))
    masked_denom = mask_mat @ i_share
    psych_raw = intensities / np.maximum(mask_floor, masked_denom)
    psych_sum = float(np.sum(psych_raw))
    occupancy = psych_raw / psych_sum if psych_sum > 1e-12 else np.full(n_f, 1.0 / max(1, n_f))

    z_comp = (raw["z_single_white"] * occupancy[:, None]).sum(axis=0)
    z_comp = z_comp / (np.linalg.norm(z_comp) + 1e-8)
    z_mix = raw["z_mix_white"]
    z_norm = w_mix * z_mix + (1.0 - w_mix) * z_comp
    return z_norm / (np.linalg.norm(z_norm) + 1e-8)


def _eval_pairs(
    stimuli: Dict[str, Dict[str, Any]],
    pairs: List[Tuple[str, str, float]],
    params: np.ndarray,
) -> Tuple[float, float]:
    if not pairs:
        return 0.0, 0.0
    needed = set()
    for a, b, _ in pairs:
        needed.add(a)
        needed.add(b)
    vecs = {k: _pool_vector(stimuli[k], params) for k in needed}
    preds = np.array([float(np.dot(vecs[a], vecs[b])) for a, b, _ in pairs], dtype=np.float64)
    tgts = np.array([h for _, _, h in pairs], dtype=np.float64)
    if np.std(preds) < 1e-12:
        return 0.0, 0.0
    r = float(stats.pearsonr(tgts, preds)[0])
    rho = float(stats.spearmanr(tgts, preds)[0])
    return r, rho


def _fit_params(
    stimuli: Dict[str, Dict[str, Any]],
    snitz_tr: List[Tuple[str, str, float]],
    ravia_tr: List[Tuple[str, str, float]],
    x0: np.ndarray,
) -> np.ndarray:
    bounds = [
        (0.40, 0.85),  # stevens_base
        (0.00, 0.35),  # stevens_steric
        (0.20, 0.90),  # mask_base
        (0.05, 0.80),  # mask_cos
        (0.05, 0.60),  # mask_floor
        (0.05, 0.70),  # w_mix
    ]

    def _obj(x: np.ndarray) -> float:
        x_c = np.clip(x, [b[0] for b in bounds], [b[1] for b in bounds])
        r_s, rho_s = _eval_pairs(stimuli, snitz_tr, x_c)
        r_r, rho_r = _eval_pairs(stimuli, ravia_tr, x_c)
        score = 0.5 * (0.7 * r_s + 0.3 * rho_s) + 0.5 * (0.7 * r_r + 0.3 * rho_r)
        l2_prior = 1e-3 * float(np.sum((x_c - x0) ** 2))
        return -score + l2_prior

    res = minimize(_obj, x0, method="Powell", bounds=bounds, options={"maxiter": 250, "ftol": 1e-4})
    return np.clip(res.x, [b[0] for b in bounds], [b[1] for b in bounds])


def main() -> None:
    stimuli, snitz_pairs, ravia_pairs = _load_or_build_dataset()
    x0 = np.array([
        DEFAULT_PARAMS["stevens_base"],
        DEFAULT_PARAMS["stevens_steric"],
        DEFAULT_PARAMS["mask_base"],
        DEFAULT_PARAMS["mask_cos"],
        DEFAULT_PARAMS["mask_floor"],
        DEFAULT_PARAMS["w_mix"],
    ], dtype=np.float64)

    r_s0, rho_s0 = _eval_pairs(stimuli, snitz_pairs, x0)
    r_r0, rho_r0 = _eval_pairs(stimuli, ravia_pairs, x0)
    logger.info(
        f"Baseline defaults: Snitz (r={r_s0:.4f}, rho={rho_s0:.4f}) | "
        f"Ravia (r={r_r0:.4f}, rho={rho_r0:.4f})"
    )

    # 5-Fold Stimulus-Disjoint CV (partition unique stimuli into 5 folds; evaluate on pairs where both stimuli are in val fold)
    rng = np.random.RandomState(42)
    snitz_stims = sorted({a for a, _, _ in snitz_pairs} | {b for _, b, _ in snitz_pairs})
    ravia_stims = sorted({a for a, _, _ in ravia_pairs} | {b for _, b, _ in ravia_pairs})
    rng.shuffle(snitz_stims)
    rng.shuffle(ravia_stims)
    s_fold = {k: i % 5 for i, k in enumerate(snitz_stims)}
    r_fold = {k: i % 5 for i, k in enumerate(ravia_stims)}

    oof_snitz_r, oof_ravia_r = [], []
    oof_snitz_r0, oof_ravia_r0 = [], []
    for f in range(5):
        s_tr = [p for p in snitz_pairs if s_fold[p[0]] != f and s_fold[p[1]] != f]
        s_va = [p for p in snitz_pairs if s_fold[p[0]] == f or s_fold[p[1]] == f]
        r_tr = [p for p in ravia_pairs if r_fold[p[0]] != f and r_fold[p[1]] != f]
        r_va = [p for p in ravia_pairs if r_fold[p[0]] == f or r_fold[p[1]] == f]

        x_f = _fit_params(stimuli, s_tr, r_tr, x0)
        rs, _ = _eval_pairs(stimuli, s_va, x_f)
        rr, _ = _eval_pairs(stimuli, r_va, x_f)
        rs0, _ = _eval_pairs(stimuli, s_va, x0)
        rr0, _ = _eval_pairs(stimuli, r_va, x0)
        oof_snitz_r.append(rs)
        oof_ravia_r.append(rr)
        oof_snitz_r0.append(rs0)
        oof_ravia_r0.append(rr0)

    logger.info(
        f"5-Fold Stimulus-Disjoint CV Mean r: "
        f"Snitz {np.mean(oof_snitz_r0):.4f} -> {np.mean(oof_snitz_r):.4f} | "
        f"Ravia {np.mean(oof_ravia_r0):.4f} -> {np.mean(oof_ravia_r):.4f}"
    )

    # Final fit on all Snitz + Ravia pairs
    x_final = _fit_params(stimuli, snitz_pairs, ravia_pairs, x0)
    r_sf, rho_sf = _eval_pairs(stimuli, snitz_pairs, x_final)
    r_rf, rho_rf = _eval_pairs(stimuli, ravia_pairs, x_final)

    out = {
        "stevens_base": round(float(x_final[0]), 4),
        "stevens_steric": round(float(x_final[1]), 4),
        "s_half_base": 1200.0,
        "mask_base": round(float(x_final[2]), 4),
        "mask_cos": round(float(x_final[3]), 4),
        "mask_floor": round(float(x_final[4]), 4),
        "w_mix": round(float(x_final[5]), 4),
        "metrics": {
            "snitz_baseline_r": round(r_s0, 4),
            "snitz_fitted_r": round(r_sf, 4),
            "snitz_fitted_rho": round(rho_sf, 4),
            "ravia_baseline_r": round(r_r0, 4),
            "ravia_fitted_r": round(r_rf, 4),
            "ravia_fitted_rho": round(rho_rf, 4),
            "cv5_snitz_mean_r": round(float(np.mean(oof_snitz_r)), 4),
            "cv5_ravia_mean_r": round(float(np.mean(oof_ravia_r)), 4),
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    logger.info(f"Fitted mixture psychophysics saved to {OUT_JSON}: {json.dumps(out)}")


if __name__ == "__main__":
    main()
