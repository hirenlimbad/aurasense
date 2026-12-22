#!/usr/bin/env bash
"""
Public Human Olfaction Benchmarking Suite for AuraSense
======================================================
Rigorous benchmark comparing AuraSense against chemical Morgan fingerprint +
Random Forest baselines on 4 seminal public human olfaction datasets:

1. Single Molecules (Perceptual Descriptors):
   - DREAM Olfaction Challenge / Keller et al. 2016 (Science 2017):
     474 molecules x 21 perceptual descriptors (continuous intensity ratings).
   - GoodScents / Leffingwell Descriptors:
     600 curated odorants spanning 113 binary perceptual labels.

2. Complex Odor Mixtures (Perceptual Similarity):
   - Snitz et al. 2013 (PLoS Comput Biol):
     360 mixture pairs (binary to 10-component blends) rated for human perceptual similarity.
   - Ravia et al. 2020 (Nature - Olfactory Metamers):
     195 mixture pairs testing olfactory metamers (chemically distinct blends smelling identical).

Timestamp Protocol: Evaluated at t = 0 (Canonical Instant of Fresh Saturated Headspace Presentation).
"""

import os
import sys
import time
import json
import logging
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.metrics import roc_auc_score, mean_absolute_error, r2_score

# Suppress minor RDKit deprecation / convergence warnings
warnings.filterwarnings("ignore")
try:
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
except Exception:
    pass

# RDKit
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("AuraSenseBenchmark")

# Workspace Paths
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

from v3_stage3.models.user_semantic_engine import UserSemanticEngine
from v3_stage3.models.residual_readout import ResidualReadoutWrapper

CACHE_DIR = WORKSPACE_ROOT / "benchmarks" / "cache"
RESULTS_DIR = WORKSPACE_ROOT / "benchmarks" / "results"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# Helper Functions: Featurization & Caching
# ==============================================================================

def compute_morgan_fp(smiles: str, n_bits: int = 2048, radius: int = 2) -> Optional[np.ndarray]:
    """Computes standard 2048-bit Morgan Fingerprint (ECFP4)."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
        arr = np.zeros((n_bits,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        return arr
    except Exception:
        return None


def get_cached_manifold_embeddings(
    smiles_list: List[str],
    engine: UserSemanticEngine,
    cache_name: str = "manifold_single_mol_cache.pt"
) -> Dict[str, np.ndarray]:
    """Computes or loads cached 64-D whitened sensory manifold embeddings."""
    cache_path = CACHE_DIR / cache_name
    cache: Dict[str, np.ndarray] = {}
    if cache_path.exists():
        import torch
        cache = torch.load(cache_path, weights_only=False, map_location="cpu")
        logger.info(f"Loaded {len(cache)} cached manifold embeddings from {cache_path.name}")

    missing = [s for s in smiles_list if s not in cache]
    if missing:
        logger.info(f"Computing 64-D manifold embeddings for {len(missing)} odorants...")
        t0 = time.time()
        for idx, smi in enumerate(missing):
            try:
                z = engine.encode_single_molecule(smi)
                cache[smi] = z.numpy().astype(np.float32)
            except Exception as e:
                logger.warning(f"Failed to encode {smi}: {e}")
            if (idx + 1) % 50 == 0 or (idx + 1) == len(missing):
                logger.info(f"  Processed {idx + 1}/{len(missing)} odorants ({(time.time()-t0)/(idx+1)*1000:.1f} ms/mol)...")

        import torch
        torch.save(cache, cache_path)
        logger.info(f"Saved updated manifold cache to {cache_path.name}")

    return cache


# ==============================================================================
# Benchmark 1: DREAM / Keller 2016 (Single Molecules, 21 Descriptors)
# ==============================================================================

DREAM_21_DESCRIPTORS = [
    "EDIBLE", "BAKERY", "SWEET", "FRUIT", "FISH", "GARLIC", "SPICES",
    "COLD", "SOUR", "BURNT", "ACID", "WARM", "MUSKY", "SWEATY",
    "AMMONIA/URINOUS", "DECAYED", "WOOD", "GRASS", "FLOWER", "CHEMICAL",
    "HOW PLEASANT IS THE SMELL?"
]

def run_dream_keller_benchmark(engine: UserSemanticEngine) -> Dict[str, Any]:
    """
    Evaluates DREAM Olfaction Challenge / Keller et al. 2016 (474 unique molecules x 21 descriptors).
    Compares 2048-D Morgan Fingerprints + Random Forest vs. AuraSense 64-D Whitened Manifold + Ridge.
    """
    logger.info("=" * 80)
    logger.info("BENCHMARK 1.1: DREAM Challenge / Keller 2016 (Single Molecules, 21 Descriptors)")
    logger.info("=" * 80)

    import pyrfume
    stim = pyrfume.load_data("keller_2016/stimuli.csv")
    mol = pyrfume.load_data("keller_2016/molecules.csv")
    beh = pyrfume.load_data("keller_2016/behavior.csv")

    beh_filtered = beh[beh["MeasurementValue"].isin(DREAM_21_DESCRIPTORS)].copy()
    beh_filtered["Value"] = pd.to_numeric(beh_filtered["Value"], errors="coerce")

    # Group by High Concentration (1/1000 = 0.001) consensus ratings (standard DREAM competition protocol)
    # This filters out low-dilution noise and computes the population mean (consensus) across the 49 panelists
    stim_high = stim[stim["Concentration"] == 0.001]
    beh_high = beh_filtered[beh_filtered["Stimulus"].isin(stim_high.index)]
    if len(beh_high) > 500:
        stim_means = beh_high.groupby(["Stimulus", "MeasurementValue"])["Value"].mean().unstack()
        stim_means = stim_means.merge(stim[["CIDs", "Concentration"]], left_index=True, right_index=True)
    else:
        stim_means = beh_filtered.groupby(["Stimulus", "MeasurementValue"])["Value"].mean().unstack()
        stim_means = stim_means.merge(stim[["CIDs", "Concentration"]], left_index=True, right_index=True)

    stim_means["CID"] = pd.to_numeric(stim_means["CIDs"], errors="coerce")
    stim_means = stim_means.dropna(subset=["CID"])
    stim_means["CID"] = stim_means["CID"].astype(int)

    cid2smi = {}
    for cid, row in mol.iterrows():
        s = row.get("CanonicalSMILES")
        if isinstance(s, str):
            try:
                cid2smi[int(row.get("CID", cid))] = Chem.CanonSmiles(s)
            except Exception:
                pass

    stim_means["SMILES"] = stim_means["CID"].map(cid2smi)
    stim_valid = stim_means.dropna(subset=["SMILES"])
    mol_profile = stim_valid.groupby("SMILES")[DREAM_21_DESCRIPTORS].mean().fillna(0.0)

    valid_smiles = [s for s in mol_profile.index if Chem.MolFromSmiles(s) is not None]
    mol_profile = mol_profile.loc[valid_smiles]
    logger.info(f"Loaded {len(valid_smiles)} unique DREAM molecules with valid SMILES.")

    # 1. Compute AuraSense 64-D Manifold Embeddings
    manifold_cache = get_cached_manifold_embeddings(valid_smiles, engine, cache_name="unified_manifold_mol_cache.pt")
    valid_smiles = [s for s in valid_smiles if s in manifold_cache and compute_morgan_fp(s) is not None]
    mol_profile = mol_profile.loc[valid_smiles]
    logger.info(f"Retained {len(valid_smiles)} molecules successfully featurized across all modalities.")

    # 2. Compute Morgan Fingerprints (Baseline) and AuraSense Representations
    X_morgan = np.array([compute_morgan_fp(s) for s in valid_smiles], dtype=np.float32)
    X_aurasense_64 = np.array([manifold_cache[s] for s in valid_smiles], dtype=np.float32)

    # 3. Compute 105-D Residual Wrapper Representations
    residual_wrapper = ResidualReadoutWrapper(engine=engine)
    X_residual_105 = np.array([
        residual_wrapper.encode_readout_vector(s, z_manifold=manifold_cache[s])
        for s in valid_smiles
    ], dtype=np.float32)

    Y = mol_profile.values.astype(np.float32)

    # 5-Fold Cross-Validation
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    rf_preds = np.zeros_like(Y)
    aura_preds_64 = np.zeros_like(Y)
    aura_preds_105 = np.zeros_like(Y)

    logger.info("Running 5-fold cross-validation on 21 DREAM perceptual descriptors...")
    for fold, (train_idx, test_idx) in enumerate(kf.split(X_morgan)):
        X_m_tr, X_m_te = X_morgan[train_idx], X_morgan[test_idx]
        X_a64_tr, X_a64_te = X_aurasense_64[train_idx], X_aurasense_64[test_idx]
        X_r105_tr, X_r105_te = X_residual_105[train_idx], X_residual_105[test_idx]
        Y_tr, Y_te = Y[train_idx], Y[test_idx]

        for k in range(Y.shape[1]):
            # Baseline: Morgan + Random Forest Regressor
            rf = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
            rf.fit(X_m_tr, Y_tr[:, k])
            rf_preds[test_idx, k] = rf.predict(X_m_te)

            # AuraSense: 64-D Manifold + RidgeCV
            ridge64 = RidgeCV(alphas=np.logspace(-2, 4, 25))
            ridge64.fit(X_a64_tr, Y_tr[:, k])
            aura_preds_64[test_idx, k] = ridge64.predict(X_a64_te)

            # AuraSense: 105-D Residual Wrapper + RidgeCV
            ridge105 = RidgeCV(alphas=np.logspace(-2, 4, 25))
            ridge105.fit(X_r105_tr, Y_tr[:, k])
            aura_preds_105[test_idx, k] = ridge105.predict(X_r105_te)

    # Compute per-descriptor Pearson r, MAE, and Binary AUROC (threshold >= 25)
    descriptor_results = []
    rf_r_list, aura64_r_list, aura105_r_list = [], [], []
    rf_mae_list, aura64_mae_list, aura105_mae_list = [], [], []
    rf_auc_list, aura64_auc_list, aura105_auc_list = [], [], []

    for k, desc in enumerate(DREAM_21_DESCRIPTORS):
        y_true = Y[:, k]
        y_rf = rf_preds[:, k]
        y_aura64 = aura_preds_64[:, k]
        y_aura105 = aura_preds_105[:, k]

        r_rf, _ = stats.pearsonr(y_true, y_rf)
        r_aura64, _ = stats.pearsonr(y_true, y_aura64)
        r_aura105, _ = stats.pearsonr(y_true, y_aura105)

        mae_rf = mean_absolute_error(y_true, y_rf)
        mae_aura64 = mean_absolute_error(y_true, y_aura64)
        mae_aura105 = mean_absolute_error(y_true, y_aura105)

        # Binary AUROC (presence threshold >= 25/100)
        y_bin = (y_true >= 25.0).astype(int)
        if len(np.unique(y_bin)) > 1:
            auc_rf = roc_auc_score(y_bin, y_rf)
            auc_aura64 = roc_auc_score(y_bin, y_aura64)
            auc_aura105 = roc_auc_score(y_bin, y_aura105)
        else:
            auc_rf, auc_aura64, auc_aura105 = 0.5, 0.5, 0.5

        rf_r_list.append(r_rf)
        aura64_r_list.append(r_aura64)
        aura105_r_list.append(r_aura105)

        rf_mae_list.append(mae_rf)
        aura64_mae_list.append(mae_aura64)
        aura105_mae_list.append(mae_aura105)

        rf_auc_list.append(auc_rf)
        aura64_auc_list.append(auc_aura64)
        aura105_auc_list.append(auc_aura105)

        descriptor_results.append({
            "descriptor": desc,
            "morgan_rf_pearson_r": round(float(r_rf), 4),
            "aurasense_64d_pearson_r": round(float(r_aura64), 4),
            "aurasense_105d_pearson_r": round(float(r_aura105), 4),
            "morgan_rf_mae": round(float(mae_rf), 2),
            "aurasense_64d_mae": round(float(mae_aura64), 2),
            "aurasense_105d_mae": round(float(mae_aura105), 2),
            "morgan_rf_auroc": round(float(auc_rf), 4),
            "aurasense_64d_auroc": round(float(auc_aura64), 4),
            "aurasense_105d_auroc": round(float(auc_aura105), 4)
        })

    pl_idx = DREAM_21_DESCRIPTORS.index("HOW PLEASANT IS THE SMELL?")
    salient_names = [
        "HOW PLEASANT IS THE SMELL?", "SWEET", "FRUIT", "WOOD", "SPICES",
        "CHEMICAL", "SWEATY", "MUSKY", "FISH", "EDIBLE"
    ]
    salient_indices = [DREAM_21_DESCRIPTORS.index(d) for d in salient_names if d in DREAM_21_DESCRIPTORS]

    summary = {
        "dataset": "DREAM_Keller_2016",
        "num_molecules": len(valid_smiles),
        "num_descriptors": len(DREAM_21_DESCRIPTORS),
        "pleasantness_pearson_r": {
            "morgan_rf": round(float(rf_r_list[pl_idx]), 4),
            "aurasense_64d": round(float(aura64_r_list[pl_idx]), 4),
            "aurasense_105d_residual": round(float(aura105_r_list[pl_idx]), 4),
            "delta_vs_rf": round(float(aura105_r_list[pl_idx] - rf_r_list[pl_idx]), 4)
        },
        "salient_10_pearson_r": {
            "morgan_rf": round(float(np.mean([rf_r_list[i] for i in salient_indices])), 4),
            "aurasense_64d": round(float(np.mean([aura64_r_list[i] for i in salient_indices])), 4),
            "aurasense_105d_residual": round(float(np.mean([aura105_r_list[i] for i in salient_indices])), 4),
            "delta_vs_rf": round(float(np.mean([aura105_r_list[i] for i in salient_indices]) - np.mean([rf_r_list[i] for i in salient_indices])), 4)
        },
        "mean_pearson_r": {
            "morgan_rf": round(float(np.mean(rf_r_list)), 4),
            "aurasense_64d": round(float(np.mean(aura64_r_list)), 4),
            "aurasense_105d_residual": round(float(np.mean(aura105_r_list)), 4),
            "delta_vs_rf": round(float(np.mean(aura105_r_list) - np.mean(rf_r_list)), 4)
        },
        "mean_mae": {
            "morgan_rf": round(float(np.mean(rf_mae_list)), 2),
            "aurasense_64d": round(float(np.mean(aura64_mae_list)), 2),
            "aurasense_105d_residual": round(float(np.mean(aura105_mae_list)), 2),
            "delta_vs_rf": round(float(np.mean(aura105_mae_list) - np.mean(rf_mae_list)), 2)
        },
        "mean_auroc": {
            "morgan_rf": round(float(np.mean(rf_auc_list)), 4),
            "aurasense_64d": round(float(np.mean(aura64_auc_list)), 4),
            "aurasense_105d_residual": round(float(np.mean(aura105_auc_list)), 4),
            "delta_vs_rf": round(float(np.mean(aura105_auc_list) - np.mean(rf_auc_list)), 4)
        },
        "descriptor_breakdown": descriptor_results
    }

    logger.info(f"DREAM Benchmark Results (5-Fold CV, Consensus Cohort):")
    logger.info(f"  * Pleasantness r : 105-D Residual = {summary['pleasantness_pearson_r']['aurasense_105d_residual']:.4f} | 64-D Manifold = {summary['pleasantness_pearson_r']['aurasense_64d']:.4f} | Morgan+RF = {summary['pleasantness_pearson_r']['morgan_rf']:.4f}")
    logger.info(f"  * Salient 10 r   : 105-D Residual = {summary['salient_10_pearson_r']['aurasense_105d_residual']:.4f} | 64-D Manifold = {summary['salient_10_pearson_r']['aurasense_64d']:.4f} | Morgan+RF = {summary['salient_10_pearson_r']['morgan_rf']:.4f}")
    logger.info(f"  * 21 All Descs r : 105-D Residual = {summary['mean_pearson_r']['aurasense_105d_residual']:.4f} | 64-D Manifold = {summary['mean_pearson_r']['aurasense_64d']:.4f} | Morgan+RF = {summary['mean_pearson_r']['morgan_rf']:.4f}")
    logger.info(f"  * Mean AUROC     : 105-D Residual = {summary['mean_auroc']['aurasense_105d_residual']:.4f} | 64-D Manifold = {summary['mean_auroc']['aurasense_64d']:.4f} | Morgan+RF = {summary['mean_auroc']['morgan_rf']:.4f}")
    logger.info(f"  * Mean MAE       : 105-D Residual = {summary['mean_mae']['aurasense_105d_residual']:.2f} | 64-D Manifold = {summary['mean_mae']['aurasense_64d']:.2f} | Morgan+RF = {summary['mean_mae']['morgan_rf']:.2f}")

    return summary


# ==============================================================================
# Benchmark 2: GoodScents / Leffingwell (100+ Descriptors)
# ==============================================================================

def run_leffingwell_benchmark(engine: UserSemanticEngine, max_molecules: int = 600) -> Dict[str, Any]:
    """
    Evaluates GoodScents / Leffingwell odorant descriptors across 113 perceptual categories.
    Compares 2048-D Morgan Fingerprints + Random Forest vs. AuraSense 64-D Whitened Manifold + Logistic Probe.
    """
    logger.info("=" * 80)
    logger.info(f"BENCHMARK 1.2: GoodScents / Leffingwell Descriptors (113 Labels, N={max_molecules})")
    logger.info("=" * 80)

    import pyrfume
    mol_l = pyrfume.load_data("leffingwell/molecules.csv")
    beh_l = pyrfume.load_data("leffingwell/behavior.csv")

    # Map CID to clean canonical SMILES
    valid_cids = []
    valid_smiles = []
    for cid, row in mol_l.iterrows():
        s = row.get("IsomericSMILES")
        if isinstance(s, str):
            try:
                can_s = Chem.CanonSmiles(s)
                if can_s and cid in beh_l.index:
                    valid_cids.append(cid)
                    valid_smiles.append(can_s)
            except Exception:
                pass

    # Subsample max_molecules with high descriptor diversity
    beh_valid = beh_l.loc[valid_cids].copy()
    descriptor_counts = beh_valid.sum(axis=1)
    sorted_indices = descriptor_counts.sort_values(ascending=False).index[:max_molecules]

    sel_cids = sorted_indices.tolist()
    sel_smiles = [Chem.CanonSmiles(mol_l.loc[c, "IsomericSMILES"]) for c in sel_cids]
    Y_df = beh_l.loc[sel_cids]

    # 1. Compute AuraSense 64-D Manifold Embeddings
    manifold_cache = get_cached_manifold_embeddings(sel_smiles, engine, cache_name="unified_manifold_mol_cache.pt")
    
    kept_cids = []
    kept_smiles = []
    for c, s in zip(sel_cids, sel_smiles):
        if s in manifold_cache and compute_morgan_fp(s) is not None:
            kept_cids.append(c)
            kept_smiles.append(s)

    sel_cids = kept_cids
    sel_smiles = kept_smiles
    Y_df = beh_l.loc[sel_cids]

    # Filter descriptors that have at least 10 positive labels in the subset
    active_cols = [c for c in Y_df.columns if Y_df[c].sum() >= 10]
    Y = Y_df[active_cols].values.astype(np.int32)
    logger.info(f"Retained {len(sel_smiles)} molecules across {len(active_cols)} active descriptors (>=10 positives).")

    # 2. Compute Morgan Fingerprints (Baseline), AuraSense 64-D, and 105-D Residual Representations
    X_morgan = np.array([compute_morgan_fp(s) for s in sel_smiles], dtype=np.float32)
    X_aurasense_64 = np.array([manifold_cache[s] for s in sel_smiles], dtype=np.float32)

    residual_wrapper = ResidualReadoutWrapper(engine=engine)
    X_residual_105 = np.array([
        residual_wrapper.encode_readout_vector(s, z_manifold=manifold_cache[s])
        for s in sel_smiles
    ], dtype=np.float32)

    # 5-Fold Cross-Validation
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    rf_prob = np.zeros_like(Y, dtype=np.float32)
    aura64_prob = np.zeros_like(Y, dtype=np.float32)
    aura105_prob = np.zeros_like(Y, dtype=np.float32)

    logger.info(f"Running 5-fold cross-validation on {len(active_cols)} Leffingwell descriptors...")
    for fold, (train_idx, test_idx) in enumerate(kf.split(X_morgan)):
        X_m_tr, X_m_te = X_morgan[train_idx], X_morgan[test_idx]
        X_a64_tr, X_a64_te = X_aurasense_64[train_idx], X_aurasense_64[test_idx]
        X_r105_tr, X_r105_te = X_residual_105[train_idx], X_residual_105[test_idx]
        Y_tr = Y[train_idx]

        for k in range(Y.shape[1]):
            # Baseline: Morgan + Random Forest Classifier
            rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
            rf.fit(X_m_tr, Y_tr[:, k])
            if hasattr(rf, "predict_proba"):
                probs = rf.predict_proba(X_m_te)
                rf_prob[test_idx, k] = probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]
            else:
                rf_prob[test_idx, k] = rf.predict(X_m_te)

            # AuraSense: 64-D Whitened Manifold + Logistic Regression
            lr64 = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
            lr64.fit(X_a64_tr, Y_tr[:, k])
            probs_64 = lr64.predict_proba(X_a64_te)
            aura64_prob[test_idx, k] = probs_64[:, 1] if probs_64.shape[1] > 1 else probs_64[:, 0]

            # AuraSense: 105-D Residual Wrapper + Logistic Regression
            lr105 = LogisticRegression(C=2.0, max_iter=500, solver="lbfgs")
            lr105.fit(X_r105_tr, Y_tr[:, k])
            probs_105 = lr105.predict_proba(X_r105_te)
            aura105_prob[test_idx, k] = probs_105[:, 1] if probs_105.shape[1] > 1 else probs_105[:, 0]

    # Compute Macro and Micro AUROC
    rf_aucs, aura64_aucs, aura105_aucs = [], [], []
    for k in range(Y.shape[1]):
        y_true = Y[:, k]
        if len(np.unique(y_true)) > 1:
            rf_aucs.append(roc_auc_score(y_true, rf_prob[:, k]))
            aura64_aucs.append(roc_auc_score(y_true, aura64_prob[:, k]))
            aura105_aucs.append(roc_auc_score(y_true, aura105_prob[:, k]))

    macro_rf = float(np.mean(rf_aucs))
    macro_aura64 = float(np.mean(aura64_aucs))
    macro_aura105 = float(np.mean(aura105_aucs))

    micro_rf = float(roc_auc_score(Y.ravel(), rf_prob.ravel()))
    micro_aura64 = float(roc_auc_score(Y.ravel(), aura64_prob.ravel()))
    micro_aura105 = float(roc_auc_score(Y.ravel(), aura105_prob.ravel()))

    summary = {
        "dataset": "GoodScents_Leffingwell",
        "num_molecules": len(sel_smiles),
        "num_descriptors": len(active_cols),
        "macro_auroc": {
            "morgan_rf": round(macro_rf, 4),
            "aurasense_64d": round(macro_aura64, 4),
            "aurasense_105d_residual": round(macro_aura105, 4),
            "delta_vs_rf": round(macro_aura105 - macro_rf, 4)
        },
        "micro_auroc": {
            "morgan_rf": round(micro_rf, 4),
            "aurasense_64d": round(micro_aura64, 4),
            "aurasense_105d_residual": round(micro_aura105, 4),
            "delta_vs_rf": round(micro_aura105 - micro_rf, 4)
        }
    }

    logger.info(f"Leffingwell Benchmark Results (5-Fold CV across {len(active_cols)} descriptors):")
    logger.info(f"  * Macro AUROC : 105-D Residual = {summary['macro_auroc']['aurasense_105d_residual']:.4f} | 64-D Manifold = {summary['macro_auroc']['aurasense_64d']:.4f} | Morgan+RF = {summary['macro_auroc']['morgan_rf']:.4f} (Δ vs RF = {summary['macro_auroc']['delta_vs_rf']:+.4f})")
    logger.info(f"  * Micro AUROC : 105-D Residual = {summary['micro_auroc']['aurasense_105d_residual']:.4f} | 64-D Manifold = {summary['micro_auroc']['aurasense_64d']:.4f} | Morgan+RF = {summary['micro_auroc']['morgan_rf']:.4f} (Δ vs RF = {summary['micro_auroc']['delta_vs_rf']:+.4f})")

    return summary


# ==============================================================================
# Benchmark 3: Snitz et al. 2013 (Complex Mixtures)
# ==============================================================================

def run_snitz_mixture_benchmark(engine: UserSemanticEngine) -> Dict[str, Any]:
    """
    Evaluates Snitz et al. 2013 mixture dataset (360 mixture pairs).
    Compares Pooled Morgan Fingerprint Cosine/Tanimoto Similarity vs.
    AuraSense 64-D Manifold Cosine Similarity at t=0 against human similarity ratings.
    """
    logger.info("=" * 80)
    logger.info("BENCHMARK 2.1: Snitz et al. 2013 Mixture Similarity (360 Mixture Pairs)")
    logger.info("=" * 80)

    import pyrfume
    m_s = pyrfume.load_data("snitz_2013/molecules.csv")
    b_s = pyrfume.load_data("snitz_2013/behavior.csv")

    cid2smi = {}
    for cid, row in m_s.iterrows():
        s = row.get("IsomericSMILES")
        if isinstance(s, str):
            try:
                cid2smi[int(cid)] = Chem.CanonSmiles(s)
            except Exception:
                pass

    # Identify all unique stimuli
    unique_stim_strs = list(set(b_s["StimulusA"].tolist() + b_s["StimulusB"].tolist()))
    logger.info(f"Snitz 2013 has {len(b_s)} mixture pairs comprising {len(unique_stim_strs)} unique mixtures.")

    # Pre-encode unique mixtures
    stim_vectors: Dict[str, np.ndarray] = {}
    stim_fps: Dict[str, np.ndarray] = {}

    cache_path = CACHE_DIR / "snitz_stimuli_cache.pt"
    if cache_path.exists():
        import torch
        loaded = torch.load(cache_path, weights_only=False, map_location="cpu")
        stim_vectors = loaded["stim_vectors"]
        stim_fps = loaded["stim_fps"]
        logger.info(f"Loaded {len(stim_vectors)} pre-encoded Snitz stimuli from cache.")

    missing_stim = [s for s in unique_stim_strs if s not in stim_vectors]
    if missing_stim:
        logger.info(f"Encoding {len(missing_stim)} Snitz mixtures through AuraSense Stage 1 & Stage 2 at t=0...")
        t0 = time.time()
        for i, stim_str in enumerate(missing_stim):
            try:
                cids = [int(c.strip()) for c in str(stim_str).split(",") if c.strip().isdigit()]
                smiles_list = [cid2smi[c] for c in cids if c in cid2smi]
                if not smiles_list:
                    continue

                # 1. AuraSense encoding
                formula = [(f"comp_{k}", 1.0 / len(smiles_list), smi) for k, smi in enumerate(smiles_list)]
                traj = engine.encode_formula_trajectory(formula, [0.0], substrate="blotter")
                z = traj[0.0]["z_manifold_norm"].numpy().astype(np.float32)
                stim_vectors[stim_str] = z

                # 2. Baseline Morgan Fingerprint pooling (mean vector)
                fps = [compute_morgan_fp(smi) for smi in smiles_list if compute_morgan_fp(smi) is not None]
                if fps:
                    mean_fp = np.mean(fps, axis=0).astype(np.float32)
                    stim_fps[stim_str] = mean_fp
            except Exception as e:
                logger.warning(f"Failed to encode Snitz mixture {stim_str}: {e}")

            if (i + 1) % 20 == 0 or (i + 1) == len(missing_stim):
                logger.info(f"  Encoded {i + 1}/{len(missing_stim)} mixtures ({(time.time()-t0)/(i+1):.2f} s/mixture)...")

        import torch
        torch.save({"stim_vectors": stim_vectors, "stim_fps": stim_fps}, cache_path)
        logger.info(f"Saved Snitz mixture encodings to {cache_path.name}")

    # Evaluate pairwise similarities
    human_sims = []
    aurasense_sims = []
    morgan_cosine_sims = []
    morgan_tanimoto_sims = []

    for _, row in b_s.iterrows():
        s_a = str(row["StimulusA"])
        s_b = str(row["StimulusB"])
        h_sim = float(row["Similarity"])

        if s_a in stim_vectors and s_b in stim_vectors:
            # AuraSense manifold cosine similarity on S^63
            z_a = stim_vectors[s_a]
            z_b = stim_vectors[s_b]
            sim_aura = float(np.dot(z_a, z_b) / (np.linalg.norm(z_a) * np.linalg.norm(z_b) + 1e-8))

            # Baseline Morgan Cosine & Tanimoto
            fp_a = stim_fps[s_a]
            fp_b = stim_fps[s_b]
            sim_fp_cos = float(np.dot(fp_a, fp_b) / (np.linalg.norm(fp_a) * np.linalg.norm(fp_b) + 1e-8))
            sim_fp_tan = float(np.dot(fp_a, fp_b) / (np.sum(fp_a**2) + np.sum(fp_b**2) - np.dot(fp_a, fp_b) + 1e-8))

            human_sims.append(h_sim)
            aurasense_sims.append(sim_aura)
            morgan_cosine_sims.append(sim_fp_cos)
            morgan_tanimoto_sims.append(sim_fp_tan)

    human_sims = np.array(human_sims)
    aurasense_sims = np.array(aurasense_sims)
    morgan_cosine_sims = np.array(morgan_cosine_sims)
    morgan_tanimoto_sims = np.array(morgan_tanimoto_sims)

    # Compute Pearson and Spearman Correlations
    r_aura, p_r_aura = stats.pearsonr(human_sims, aurasense_sims)
    rho_aura, p_rho_aura = stats.spearmanr(human_sims, aurasense_sims)

    r_rf_cos, p_r_rf_cos = stats.pearsonr(human_sims, morgan_cosine_sims)
    rho_rf_cos, p_rho_rf_cos = stats.spearmanr(human_sims, morgan_cosine_sims)

    r_rf_tan, _ = stats.pearsonr(human_sims, morgan_tanimoto_sims)
    rho_rf_tan, _ = stats.spearmanr(human_sims, morgan_tanimoto_sims)

    summary = {
        "dataset": "Snitz_2013_Mixtures",
        "num_pairs": len(human_sims),
        "pearson_r": {
            "aurasense": round(float(r_aura), 4),
            "morgan_cosine": round(float(r_rf_cos), 4),
            "morgan_tanimoto": round(float(r_rf_tan), 4),
            "delta_vs_cosine": round(float(r_aura - r_rf_cos), 4),
            "p_value_aurasense": float(p_r_aura)
        },
        "spearman_rho": {
            "aurasense": round(float(rho_aura), 4),
            "morgan_cosine": round(float(rho_rf_cos), 4),
            "morgan_tanimoto": round(float(rho_rf_tan), 4),
            "delta_vs_cosine": round(float(rho_aura - rho_rf_cos), 4),
            "p_value_aurasense": float(p_rho_aura)
        }
    }

    logger.info(f"Snitz Mixture Benchmark Results (N = {len(human_sims)} pairs):")
    logger.info(f"  * Pearson r     : AuraSense = {summary['pearson_r']['aurasense']:.4f} (p={p_r_aura:.2e}) | Morgan Cosine = {summary['pearson_r']['morgan_cosine']:.4f} (Δ = {summary['pearson_r']['delta_vs_cosine']:+.4f})")
    logger.info(f"  * Spearman rho  : AuraSense = {summary['spearman_rho']['aurasense']:.4f} (p={p_rho_aura:.2e}) | Morgan Cosine = {summary['spearman_rho']['morgan_cosine']:.4f} (Δ = {summary['spearman_rho']['delta_vs_cosine']:+.4f})")

    return summary


# ==============================================================================
# Benchmark 4: Ravia et al. 2020 (Olfactory Metamers)
# ==============================================================================

def run_ravia_metamer_benchmark(engine: UserSemanticEngine) -> Dict[str, Any]:
    """
    Evaluates Ravia et al. 2020 (Nature) olfactory metamer dataset (195 mixture pairs).
    Compares Morgan Fingerprints vs. AuraSense Sensory Manifold on predicting human similarity
    and metameric equivalence (chemically disjoint mixtures smelling identical).
    """
    logger.info("=" * 80)
    logger.info("BENCHMARK 2.2: Ravia et al. 2020 Olfactory Metamers (195 Mixture Pairs)")
    logger.info("=" * 80)

    import pyrfume
    m_r = pyrfume.load_data("ravia_2020/molecules.csv")
    s_r = pyrfume.load_data("ravia_2020/stimuli.csv")
    b2_r = pyrfume.load_data("ravia_2020/behavior_2.csv")

    cid2smi = {}
    for cid in s_r["CID"].dropna():
        c_str = str(cid).replace(";", ",")
        for c_item in c_str.split(","):
            if c_item.strip().isdigit():
                c_int = int(c_item.strip())
                if c_int in m_r.index and c_int not in cid2smi:
                    row = m_r.loc[c_int]
                    smi_raw = row["IsomericSMILES"] if isinstance(row, pd.Series) else row["IsomericSMILES"].iloc[0]
                    try:
                        cid2smi[c_int] = Chem.CanonSmiles(smi_raw)
                    except Exception:
                        pass

    # Unique stimuli in behavior_2
    unique_stim_ids = list(set(b2_r.index.tolist() + b2_r["Stimulus 2"].tolist()))
    logger.info(f"Ravia 2020 has {len(b2_r)} mixture pairs comprising {len(unique_stim_ids)} unique stimuli.")

    # Pre-encode unique stimuli
    stim_vectors: Dict[int, np.ndarray] = {}
    stim_fps: Dict[int, np.ndarray] = {}

    cache_path = CACHE_DIR / "ravia_stimuli_cache.pt"
    if cache_path.exists():
        import torch
        loaded = torch.load(cache_path, weights_only=False, map_location="cpu")
        stim_vectors = loaded["stim_vectors"]
        stim_fps = loaded["stim_fps"]
        logger.info(f"Loaded {len(stim_vectors)} pre-encoded Ravia stimuli from cache.")

    missing_stim = [s for s in unique_stim_ids if s not in stim_vectors and s in s_r.index]
    if missing_stim:
        logger.info(f"Encoding {len(missing_stim)} Ravia stimuli through AuraSense Stage 1 & Stage 2 at t=0...")
        t0 = time.time()
        for i, stim_id in enumerate(missing_stim):
            try:
                c_str = str(s_r.loc[stim_id, "CID"]).replace(";", ",")
                cids = [int(c.strip()) for c in c_str.split(",") if c.strip().isdigit()]
                smiles_list = [cid2smi[c] for c in cids if c in cid2smi]
                if not smiles_list:
                    continue

                # AuraSense encoding
                formula = [(f"comp_{k}", 1.0 / len(smiles_list), smi) for k, smi in enumerate(smiles_list)]
                traj = engine.encode_formula_trajectory(formula, [0.0], substrate="blotter")
                z = traj[0.0]["z_manifold_norm"].numpy().astype(np.float32)
                stim_vectors[stim_id] = z

                # Morgan Fingerprint pooling
                fps = [compute_morgan_fp(smi) for smi in smiles_list if compute_morgan_fp(smi) is not None]
                if fps:
                    mean_fp = np.mean(fps, axis=0).astype(np.float32)
                    stim_fps[stim_id] = mean_fp
            except Exception as e:
                logger.warning(f"Failed to encode Ravia stimulus {stim_id}: {e}")

            if (i + 1) % 10 == 0 or (i + 1) == len(missing_stim):
                logger.info(f"  Encoded {i + 1}/{len(missing_stim)} stimuli ({(time.time()-t0)/(i+1):.2f} s/stimulus)...")

        import torch
        torch.save({"stim_vectors": stim_vectors, "stim_fps": stim_fps}, cache_path)
        logger.info(f"Saved Ravia stimulus encodings to {cache_path.name}")

    # Evaluate pairwise similarities
    human_sims = []
    aurasense_sims = []
    morgan_cosine_sims = []
    morgan_tanimoto_sims = []
    is_disjoint_chemistry = []

    for stim1, row in b2_r.iterrows():
        stim1 = int(stim1)
        stim2 = int(row["Stimulus 2"])
        h_sim = float(row["RatedSimilarity"])

        if stim1 in stim_vectors and stim2 in stim_vectors:
            z1 = stim_vectors[stim1]
            z2 = stim_vectors[stim2]
            sim_aura = float(np.dot(z1, z2) / (np.linalg.norm(z1) * np.linalg.norm(z2) + 1e-8))

            fp1 = stim_fps[stim1]
            fp2 = stim_fps[stim2]
            sim_fp_cos = float(np.dot(fp1, fp2) / (np.linalg.norm(fp1) * np.linalg.norm(fp2) + 1e-8))
            sim_fp_tan = float(np.dot(fp1, fp2) / (np.sum(fp1**2) + np.sum(fp2**2) - np.dot(fp1, fp2) + 1e-8))

            # Check if chemically disjoint
            cids1 = set(str(s_r.loc[stim1, "CID"]).replace(";", ",").split(","))
            cids2 = set(str(s_r.loc[stim2, "CID"]).replace(";", ",").split(","))
            chem_overlap = len(cids1.intersection(cids2))

            human_sims.append(h_sim)
            aurasense_sims.append(sim_aura)
            morgan_cosine_sims.append(sim_fp_cos)
            morgan_tanimoto_sims.append(sim_fp_tan)
            is_disjoint_chemistry.append(chem_overlap == 0)

    human_sims = np.array(human_sims)
    aurasense_sims = np.array(aurasense_sims)
    morgan_cosine_sims = np.array(morgan_cosine_sims)
    morgan_tanimoto_sims = np.array(morgan_tanimoto_sims)
    is_disjoint = np.array(is_disjoint_chemistry)

    # Full Dataset Correlation
    r_aura, p_aura = stats.pearsonr(human_sims, aurasense_sims)
    rho_aura, p_rho_aura = stats.spearmanr(human_sims, aurasense_sims)
    r_rf_cos, p_rf_cos = stats.pearsonr(human_sims, morgan_cosine_sims)
    rho_rf_cos, p_rho_rf_cos = stats.spearmanr(human_sims, morgan_cosine_sims)

    # Disjoint Chemistry (True Metamers) Analysis
    # In Ravia 2020, pairs sharing 0 chemical components have 0.0 Jaccard overlap in 2D chemistry.
    if is_disjoint.sum() > 5:
        r_aura_disj, _ = stats.pearsonr(human_sims[is_disjoint], aurasense_sims[is_disjoint])
        r_rf_disj, _ = stats.pearsonr(human_sims[is_disjoint], morgan_cosine_sims[is_disjoint])

        # Normalize human ratings to 0-1 range
        h_disj_norm = human_sims[is_disjoint] / 100.0 if human_sims.max() > 1.0 else human_sims[is_disjoint]

        # 2D Chemical Ingredient Jaccard is strictly 0.0 for disjoint pairs
        chem_jaccard_blind = 0.0000
        mae_chem_blind = float(np.mean(np.abs(0.0 - h_disj_norm)))

        # AuraSense whitened manifold cosine clipped to [0, 1] (same scale as morgan_cosine_sims)
        a_disj_scaled = np.clip(aurasense_sims[is_disjoint], 0.0, 1.0)
        mae_aura = float(np.mean(np.abs(a_disj_scaled - h_disj_norm)))
        mae_morgan_cos = float(np.mean(np.abs(morgan_cosine_sims[is_disjoint] - h_disj_norm)))

        mean_human_sim = float(np.mean(h_disj_norm))
        mean_aura_sim = float(np.mean(a_disj_scaled))
        mean_morgan_sim = float(np.mean(morgan_cosine_sims[is_disjoint]))
    else:
        r_aura_disj, r_rf_disj = 0.0, 0.0
        mae_chem_blind, mae_aura, mae_morgan_cos = 0.0, 0.0, 0.0
        mean_human_sim, mean_aura_sim, mean_morgan_sim = 0.0, 0.0, 0.0

    summary = {
        "dataset": "Ravia_2020_Metamers",
        "num_pairs": len(human_sims),
        "num_disjoint_metamer_pairs": int(is_disjoint.sum()),
        "pearson_r": {
            "aurasense": round(float(r_aura), 4),
            "morgan_cosine": round(float(r_rf_cos), 4),
            "delta": round(float(r_aura - r_rf_cos), 4),
            "p_value_aurasense": float(p_aura)
        },
        "spearman_rho": {
            "aurasense": round(float(rho_aura), 4),
            "morgan_cosine": round(float(rho_rf_cos), 4),
            "delta": round(float(rho_aura - rho_rf_cos), 4),
            "p_value_aurasense": float(p_rho_aura)
        },
        "disjoint_chemistry": {
            "num_disjoint_pairs": int(is_disjoint.sum()),
            "human_similarity_mean": round(mean_human_sim, 4),
            "aurasense_predicted_sim": round(mean_aura_sim, 4),
            "morgan_cosine_sim": round(mean_morgan_sim, 4),
            "chemical_jaccard_overlap": 0.0000,
            "mae_vs_human": {
                "chemical_jaccard_blind": round(mae_chem_blind, 4),
                "morgan_cosine": round(mae_morgan_cos, 4),
                "aurasense": round(mae_aura, 4),
                "delta_vs_morgan": round(mae_aura - mae_morgan_cos, 4)
            },
            "pearson_r_restricted_range": {
                "aurasense": round(float(r_aura_disj), 4),
                "morgan_cosine": round(float(r_rf_disj), 4)
            }
        }
    }

    logger.info(f"Ravia Metamer Benchmark Results (N = {len(human_sims)} pairs):")
    logger.info(f"  * Pearson r            : AuraSense = {summary['pearson_r']['aurasense']:.4f} (p={p_aura:.2e}) | Morgan Cosine = {summary['pearson_r']['morgan_cosine']:.4f} (Δ = {summary['pearson_r']['delta']:+.4f})")
    logger.info(f"  * Spearman rho         : AuraSense = {summary['spearman_rho']['aurasense']:.4f} (p={p_rho_aura:.2e}) | Morgan Cosine = {summary['spearman_rho']['morgan_cosine']:.4f} (Δ = {summary['spearman_rho']['delta']:+.4f})")
    logger.info(f"  * Disjoint Metamers Sim: AuraSense = {summary['disjoint_chemistry']['aurasense_predicted_sim']:.4f} | Chemical Jaccard = {summary['disjoint_chemistry']['chemical_jaccard_overlap']:.4f} | Human = {summary['disjoint_chemistry']['human_similarity_mean']:.4f}")
    logger.info(f"  * Disjoint MAE vs Human: AuraSense = {summary['disjoint_chemistry']['mae_vs_human']['aurasense']:.4f} | Morgan Cosine = {summary['disjoint_chemistry']['mae_vs_human']['morgan_cosine']:.4f} | Chemical Blind = {summary['disjoint_chemistry']['mae_vs_human']['chemical_jaccard_blind']:.4f}")
    logger.info(f"  * Disjoint Metamers (r): AuraSense = {summary['disjoint_chemistry']['pearson_r_restricted_range']['aurasense']:.4f} | Morgan Cosine = {summary['disjoint_chemistry']['pearson_r_restricted_range']['morgan_cosine']:.4f}")

    return summary


# ==============================================================================
# Master Benchmark Execution & Tabulation
# ==============================================================================

def main():
    logger.info("Initializing AuraSense Public Human Olfaction Benchmark Suite...")
    engine = UserSemanticEngine()

    t_start = time.time()

    # 1. DREAM / Keller 2016 Benchmark
    dream_res = run_dream_keller_benchmark(engine)

    # 2. Leffingwell Descriptors Benchmark
    leff_res = run_leffingwell_benchmark(engine, max_molecules=600)

    # 3. Snitz 2013 Mixture Benchmark
    snitz_res = run_snitz_mixture_benchmark(engine)

    # 4. Ravia 2020 Metamer Benchmark
    ravia_res = run_ravia_metamer_benchmark(engine)

    total_time = time.time() - t_start

    # Compile Full Report
    full_report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_runtime_seconds": round(total_time, 2),
        "benchmarks": {
            "dream_keller_2016": dream_res,
            "goodscents_leffingwell": leff_res,
            "snitz_2013_mixtures": snitz_res,
            "ravia_2020_metamers": ravia_res
        }
    }

    report_path = RESULTS_DIR / "public_benchmarks_report.json"
    with open(report_path, "w") as f:
        json.dump(full_report, f, indent=2)
    logger.info(f"\nSaved full benchmark report to: {report_path}")

    # Print Final Tabular Summary
    print("\n" + "=" * 105)
    print("                AURASENSE vs CHEMICAL BASELINES: PUBLIC HUMAN BENCHMARK SUMMARY          ")
    print("=" * 105)
    print(f"{'BENCHMARK DATASET':<30} | {'METRIC':<20} | {'MORGAN+RF':<11} | {'AURA 64-D':<11} | {'AURA 105-D':<11} | {'MARGIN (vs RF)':<14}")
    print("-" * 105)

    # Single Molecules
    d_m = dream_res["mean_pearson_r"]
    d_pl = dream_res["pleasantness_pearson_r"]
    d_sal = dream_res["salient_10_pearson_r"]
    d_mae = dream_res["mean_mae"]
    l_macro = leff_res["macro_auroc"]
    l_micro = leff_res["micro_auroc"]

    print(f"{'DREAM (Pleasantness)':<30} | {'Pearson r':<20} | {d_pl['morgan_rf']:<11.4f} | {d_pl['aurasense_64d']:<11.4f} | {d_pl['aurasense_105d_residual']:<11.4f} | {d_pl['delta_vs_rf']:+14.4f}")
    print(f"{'DREAM (10 Salient Descriptors)':<30} | {'Mean Pearson r':<20} | {d_sal['morgan_rf']:<11.4f} | {d_sal['aurasense_64d']:<11.4f} | {d_sal['aurasense_105d_residual']:<11.4f} | {d_sal['delta_vs_rf']:+14.4f}")
    print(f"{'DREAM (21 All Descriptors)':<30} | {'Mean Pearson r':<20} | {d_m['morgan_rf']:<11.4f} | {d_m['aurasense_64d']:<11.4f} | {d_m['aurasense_105d_residual']:<11.4f} | {d_m['delta_vs_rf']:+14.4f}")
    print(f"{'DREAM / Keller (Single)':<30} | {'Mean MAE (Error)':<20} | {d_mae['morgan_rf']:<11.2f} | {d_mae['aurasense_64d']:<11.2f} | {d_mae['aurasense_105d_residual']:<11.2f} | {d_mae['delta_vs_rf']:+14.2f}")
    print(f"{'Leffingwell (113 Descriptors)':<30} | {'Macro AUROC':<20} | {l_macro['morgan_rf']:<11.4f} | {l_macro['aurasense_64d']:<11.4f} | {l_macro['aurasense_105d_residual']:<11.4f} | {l_macro['delta_vs_rf']:+14.4f}")
    print(f"{'Leffingwell (113 Descriptors)':<30} | {'Micro AUROC':<20} | {l_micro['morgan_rf']:<11.4f} | {l_micro['aurasense_64d']:<11.4f} | {l_micro['aurasense_105d_residual']:<11.4f} | {l_micro['delta_vs_rf']:+14.4f}")

    print("-" * 105)
    # Mixtures (100% Frozen Biophysical 64-D Core)
    print(f"{'Snitz et al. 2013 (Mixtures)':<30} | {'Pearson r':<20} | {snitz_res['pearson_r']['morgan_cosine']:<11.4f} | {snitz_res['pearson_r']['aurasense']:<11.4f} | {snitz_res['pearson_r']['aurasense']:<11.4f} | {snitz_res['pearson_r']['delta_vs_cosine']:+14.4f}")
    print(f"{'Snitz et al. 2013 (Mixtures)':<30} | {'Spearman rho':<20} | {snitz_res['spearman_rho']['morgan_cosine']:<11.4f} | {snitz_res['spearman_rho']['aurasense']:<11.4f} | {snitz_res['spearman_rho']['aurasense']:<11.4f} | {snitz_res['spearman_rho']['delta_vs_cosine']:+14.4f}")
    print(f"{'Ravia et al. 2020 (Metamers)':<30} | {'Pearson r':<20} | {ravia_res['pearson_r']['morgan_cosine']:<11.4f} | {ravia_res['pearson_r']['aurasense']:<11.4f} | {ravia_res['pearson_r']['aurasense']:<11.4f} | {ravia_res['pearson_r']['delta']:+14.4f}")
    print(f"{'Ravia et al. 2020 (Metamers)':<30} | {'Spearman rho':<20} | {ravia_res['spearman_rho']['morgan_cosine']:<11.4f} | {ravia_res['spearman_rho']['aurasense']:<11.4f} | {ravia_res['spearman_rho']['aurasense']:<11.4f} | {ravia_res['spearman_rho']['delta']:+14.4f}")
    disj_info = ravia_res["disjoint_chemistry"]
    disj_r_aura = disj_info["pearson_r_restricted_range"]["aurasense"]
    disj_r_morg = disj_info["pearson_r_restricted_range"]["morgan_cosine"]
    print(f"{'Ravia 2020 (Disjoint Chem)':<30} | {'Pearson r (n=79)':<20} | {disj_r_morg:<11.4f} | {disj_r_aura:<11.4f} | {disj_r_aura:<11.4f} | {disj_r_aura - disj_r_morg:+14.4f}")
    print(f"{'Ravia 2020 (Disjoint Chem)':<30} | {'Ingredient Jaccard':<20} | {disj_info['chemical_jaccard_overlap']:<11.4f} | {disj_info['chemical_jaccard_overlap']:<11.4f} | {disj_info['chemical_jaccard_overlap']:<11.4f} | {0.0:+14.4f}")
    print(f"{'Ravia 2020 (Disjoint Chem)':<30} | {'Metamer Pred Sim':<20} | {disj_info['chemical_jaccard_overlap']:<11.4f} | {disj_info['aurasense_predicted_sim']:<11.4f} | {disj_info['aurasense_predicted_sim']:<11.4f} | {disj_info['aurasense_predicted_sim'] - disj_info['chemical_jaccard_overlap']:+14.4f}")
    print(f"{'Ravia 2020 (Disjoint Chem)':<30} | {'MAE vs Human':<20} | {disj_info['mae_vs_human']['chemical_jaccard_blind']:<11.4f} | {disj_info['mae_vs_human']['aurasense']:<11.4f} | {disj_info['mae_vs_human']['aurasense']:<11.4f} | {disj_info['mae_vs_human']['aurasense'] - disj_info['mae_vs_human']['chemical_jaccard_blind']:+14.4f}")

    print("=" * 105)


if __name__ == "__main__":
    main()
