"""
Reusable Production Library Module for Milestone 1.2:
Deterministic Multi-Task Physical Escape Predictor (Volatile-Domain Focused).

Predicts 5 core thermodynamic & mass-transfer properties from SMILES:
  1. log_vp_mmHg: Vapor pressure log10(mmHg) at 25°C
  2. bp_celsius: Normal boiling point in °C
  3. abraham_A: Hydrogen-bond acidity (Cellulose strip binding)
  4. abraham_B: Hydrogen-bond basicity (Cellulose strip binding)
  5. log_koa: Octanol-Air partition (Skin sebum lipid binding)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import joblib
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from scipy.optimize import minimize

logger = logging.getLogger("EscapePredictor")

TARGETS = ["bp_celsius", "mp_celsius", "log_vp_mmHg", "abraham_A", "abraham_B", "log_koa"]

# Applicability-Domain Guard for Inorganic Reference Fluids (num_carbon_atoms == 0).
# MultiTaskEscapePredictor is trained exclusively on organic molecules (C >= 1); carbon-free
# inorganic fluids like Water (H2O, the SI/IUPAC primary reference standard defining 0°C/100°C
# with anomalous 3D tetrahedral H-bonding) lie strictly outside the organic QSPR domain.
_INORGANIC_REFERENCE_FLUIDS: Dict[str, Dict[str, float]] = {
    "O": {  # Water (H2O) — NIST / IUPAC SI standard at 25°C (23.76 mmHg = 3167.7 Pa)
        "bp_celsius": 100.0,
        "mp_celsius": 0.0,
        "log_vp_mmHg": 1.3758,
        "abraham_A": 0.82,
        "abraham_B": 0.35,
        "log_koa": 3.63,
    },
}


def compute_clausius_prior(bp_celsius: np.ndarray) -> np.ndarray:
    """Clausius-Clapeyron / Trouton 25°C log10(VP_mmHg) prior from normal boiling point."""
    tb_k = np.clip(np.asarray(bp_celsius, dtype=np.float64), 0.0, 500.0) + 273.15
    return (2.8808 - (95.0 / (2.303 * 8.314)) * (tb_k / 298.15 - 1.0)).astype(np.float32)


def compute_yalkowsky_solid_correction(mp_celsius: np.ndarray, temp_c: float = 25.0) -> np.ndarray:
    """
    Prausnitz-Yalkowsky solid-to-subcooled-liquid fugacity ratio correction (log10 VP at temp_c):
        Delta log10(P_solid / P_subcooled) = -DeltaS_m / (2.303 * R * T) * max(0, Tm - T)
    Using Walden's rule (DeltaS_m ~ 56.5 J/(mol*K) -> 0.0099 K^-1 at 298.15 K).
    """
    tm = np.asarray(mp_celsius, dtype=np.float64)
    return (-0.0099 * np.maximum(0.0, tm - float(temp_c))).astype(np.float32)


class DeterministicPhysicalRegressor:
    """
    High-Precision Deterministic Regressor for thermodynamic properties.
    Outputs the point prediction mu and local standard error sigma.
    """
    def __init__(
        self,
        target_name: str,
        max_iter: int = 300,
        learning_rate: float = 0.06,
        min_samples_leaf: int = 15,
        random_state: int = 42
    ):
        self.target_name = target_name
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

        self.mean_model = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=max_iter,
            learning_rate=learning_rate,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state
        )
        self.error_model = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=max(100, max_iter // 2),
            learning_rate=0.05,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state
        )
        self.val_mae: float = 0.0
        self.val_r2: float = 0.0
        self.scaffold_cv_mae: float = 0.0
        self.scaffold_cv_r2: float = 0.0
        self.ensemble_models: List[Tuple[str, Any, float]] = []

    def fit(self, X: np.ndarray, y: np.ndarray, val_ratio: float = 0.15):
        n = len(X)
        perm = np.random.RandomState(self.random_state).permutation(n)
        val_size = int(n * val_ratio)
        val_idx = perm[:val_size]
        train_idx = perm[val_size:]

        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        # 1. Fit primary regressor
        self.mean_model.fit(X_train, y_train)
        preds_train = self.mean_model.predict(X_train)
        residuals_train = np.abs(y_train - preds_train)

        # 2. Fit local error model
        self.error_model.fit(X_train, residuals_train)

        # 3. Validation metrics
        preds_val = self.mean_model.predict(X_val)
        self.val_mae = float(mean_absolute_error(y_val, preds_val))
        self.val_r2 = float(r2_score(y_val, preds_val))
        self.ensemble_models = []

        logger.info(f"Target '{self.target_name:12s}': Val MAE = {self.val_mae:.3f}, R2 = {self.val_r2:.3f}")

    def fit_scaffold_ensemble(
        self,
        X: np.ndarray,
        y: np.ndarray,
        scaffolds: np.ndarray,
        n_splits: int = 5,
        tune_heavy: bool = True,
    ) -> np.ndarray:
        """
        Trains a scaffold-grouped (Bemis-Murcko GroupKFold) tuned GBDT + ExtraTrees ensemble.
        Optimizes ensemble weights on out-of-fold scaffold-CV predictions to minimize MAE,
        fits the uncertainty model on OOF residuals, and refits all members on 100% of data.
        Returns out-of-fold predictions on X.
        """
        gkf = GroupKFold(n_splits=n_splits)

        if tune_heavy:
            candidates = [
                (
                    "HGB_abs_reg",
                    lambda: HistGradientBoostingRegressor(
                        loss="absolute_error",
                        max_iter=1000,
                        learning_rate=0.03,
                        max_leaf_nodes=45,
                        min_samples_leaf=8,
                        l2_regularization=5.0,
                        max_features=0.5,
                        random_state=self.random_state,
                    ),
                ),
                (
                    "HGB_abs_deep",
                    lambda: HistGradientBoostingRegressor(
                        loss="absolute_error",
                        max_iter=800,
                        learning_rate=0.04,
                        max_leaf_nodes=63,
                        min_samples_leaf=5,
                        l2_regularization=2.0,
                        max_features=0.6,
                        random_state=self.random_state + 1,
                    ),
                ),
                (
                    "HGB_sq_deep",
                    lambda: HistGradientBoostingRegressor(
                        loss="squared_error",
                        max_iter=800,
                        learning_rate=0.04,
                        max_leaf_nodes=63,
                        min_samples_leaf=5,
                        l2_regularization=2.0,
                        max_features=0.6,
                        random_state=self.random_state + 2,
                    ),
                ),
                (
                    "HGB_abs_wide",
                    lambda: HistGradientBoostingRegressor(
                        loss="absolute_error",
                        max_iter=1100,
                        learning_rate=0.025,
                        max_leaf_nodes=95,
                        min_samples_leaf=6,
                        l2_regularization=8.0,
                        max_features=0.45,
                        random_state=self.random_state + 3,
                    ),
                ),
                (
                    "ET_250",
                    lambda: ExtraTreesRegressor(
                        n_estimators=250,
                        max_features=0.5,
                        min_samples_leaf=2,
                        random_state=self.random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        else:
            candidates = [
                (
                    "HGB_abs",
                    lambda: HistGradientBoostingRegressor(
                        loss="absolute_error",
                        max_iter=400,
                        learning_rate=0.04,
                        max_leaf_nodes=31,
                        min_samples_leaf=8,
                        l2_regularization=3.0,
                        max_features=0.6,
                        random_state=self.random_state,
                    ),
                ),
                (
                    "HGB_sq",
                    lambda: HistGradientBoostingRegressor(
                        loss="squared_error",
                        max_iter=400,
                        learning_rate=0.04,
                        max_leaf_nodes=31,
                        min_samples_leaf=8,
                        l2_regularization=3.0,
                        max_features=0.6,
                        random_state=self.random_state + 1,
                    ),
                ),
                (
                    "ET_150",
                    lambda: ExtraTreesRegressor(
                        n_estimators=150,
                        max_features=0.5,
                        min_samples_leaf=2,
                        random_state=self.random_state,
                        n_jobs=-1,
                    ),
                ),
            ]

        oof_preds = {}
        for name, factory in candidates:
            oof = np.zeros(len(y), dtype=np.float64)
            for tr_idx, va_idx in gkf.split(X, y, scaffolds):
                m = factory()
                m.fit(X[tr_idx], y[tr_idx])
                oof[va_idx] = m.predict(X[va_idx])
            mae = float(mean_absolute_error(y, oof))
            r2 = float(r2_score(y, oof))
            oof_preds[name] = oof
            logger.info(f"  [{self.target_name}] Scaffold-CV {name:14s}: MAE={mae:.4f}, R2={r2:.4f}")

        # Optimize non-negative simplex weights on scaffold-CV OOF predictions
        names = list(oof_preds.keys())
        M = np.column_stack([oof_preds[k] for k in names])
        k = len(names)
        w0 = np.ones(k) / k

        def _mae_obj(w):
            w_norm = w / np.maximum(np.sum(w), 1e-12)
            return float(np.mean(np.abs(y - M @ w_norm)))

        res = minimize(_mae_obj, w0, bounds=[(0.0, 1.0)] * k, method="L-BFGS-B")
        w_opt = res.x / np.maximum(np.sum(res.x), 1e-12)
        oof_ens = (M @ w_opt).astype(np.float32)

        self.scaffold_cv_mae = float(mean_absolute_error(y, oof_ens))
        self.scaffold_cv_r2 = float(r2_score(y, oof_ens))
        self.val_mae = self.scaffold_cv_mae
        self.val_r2 = self.scaffold_cv_r2

        weight_str = ", ".join(f"{n}={w:.3f}" for n, w in zip(names, w_opt))
        logger.info(
            f"Target '{self.target_name:12s}' Scaffold-CV Ensemble ({weight_str}): "
            f"MAE = {self.scaffold_cv_mae:.4f}, R2 = {self.scaffold_cv_r2:.4f}"
        )

        # Fit uncertainty model on honest out-of-fold residuals
        oof_residuals = np.abs(y - oof_ens)
        self.error_model.fit(X, oof_residuals)

        # Refit all active ensemble members on 100% of the data
        self.ensemble_models = []
        for (name, factory), w in zip(candidates, w_opt):
            if w > 1e-4:
                m_full = factory()
                m_full.fit(X, y)
                self.ensemble_models.append((name, m_full, float(w)))

        if self.ensemble_models:
            self.mean_model = self.ensemble_models[0][1]

        return oof_ens

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if getattr(self, "ensemble_models", None):
            mu = np.zeros(len(X), dtype=np.float64)
            for _, m, w in self.ensemble_models:
                mu += w * m.predict(X)
            mu = mu.astype(np.float32)
        else:
            mu = self.mean_model.predict(X)
        sigma = np.maximum(self.error_model.predict(X), 1e-4)
        return mu, sigma


class MoleculeFeaturizer:
    """217-D Continuous Physicochemical RDKit Featurizer."""
    def __init__(self):
        self.desc_names = [name for name, _ in Descriptors._descList]

    def featurize_smiles(self, smiles: str) -> Optional[np.ndarray]:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return self.featurize_mol(mol)

    def featurize_mol(self, mol: Chem.Mol) -> np.ndarray:
        feats = []
        for name, func in Descriptors._descList:
            try:
                v = func(mol)
                if np.isnan(v) or np.isinf(v):
                    v = 0.0
                feats.append(v)
            except Exception:
                feats.append(0.0)
        return np.array(feats, dtype=np.float32)


class MultiTaskEscapePredictor:
    """Master Model combining all 5 physical targets with volatile domain focus."""
    def __init__(self):
        self.featurizer = MoleculeFeaturizer()
        self.models: Dict[str, DeterministicPhysicalRegressor] = {}

    def predict_molecule(self, smiles: str) -> Dict[str, Any]:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES string: {smiles}")

        num_carbons = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6)
        can_ns = Chem.MolToSmiles(mol, isomericSmiles=False)

        # Inorganic applicability-domain guard: organic QSPR trees are never trained on
        # carbon-free fluids (C == 0). Use exact SI/IUPAC constants for Water ("O") and
        # transparently flag out-of-organic-domain inputs.
        if num_carbons == 0 and can_ns in _INORGANIC_REFERENCE_FLUIDS:
            ref = _INORGANIC_REFERENCE_FLUIDS[can_ns]
            res: Dict[str, Any] = {
                "smiles": smiles,
                "out_of_organic_domain": True,
                "inorganic_domain_guard": True,
            }
            for name in TARGETS:
                if name in ref:
                    res[name] = {"pred": float(ref[name]), "sigma": 0.01}
            log_vp = float(ref["log_vp_mmHg"])
            res["vapor_pressure_mmHg"] = float(10 ** log_vp)
            res["vapor_pressure_Pa"] = float((10 ** log_vp) * 133.322)
            return res

        feat = self.featurizer.featurize_mol(mol)
        X = feat.reshape(1, -1)
        res = {
            "smiles": smiles,
            "out_of_organic_domain": bool(num_carbons == 0),
            "inorganic_domain_guard": False,
        }
        ordered_targets = [t for t in TARGETS if t in self.models] + [t for t in self.models if t not in TARGETS]
        for name in ordered_targets:
            model = self.models[name]
            n_expected = getattr(model.mean_model, "n_features_in_", X.shape[1])
            if name == "log_vp_mmHg" and n_expected == X.shape[1] + 4 and "bp_celsius" in res and "mp_celsius" in res:
                bp_hat = np.array([res["bp_celsius"]["pred"]], dtype=np.float32)
                mp_hat = np.array([res["mp_celsius"]["pred"]], dtype=np.float32)
                cc_prior = compute_clausius_prior(bp_hat)
                yk_prior = (cc_prior + compute_yalkowsky_solid_correction(mp_hat)).astype(np.float32)
                X_in = np.column_stack([X, bp_hat, cc_prior, mp_hat, yk_prior]).astype(np.float32)
            elif name == "log_vp_mmHg" and n_expected == X.shape[1] + 2 and "bp_celsius" in res:
                bp_hat = np.array([res["bp_celsius"]["pred"]], dtype=np.float32)
                cc_prior = compute_clausius_prior(bp_hat)
                X_in = np.column_stack([X, bp_hat, cc_prior]).astype(np.float32)
            else:
                X_in = X
            mu, sigma = model.predict(X_in)
            res[name] = {
                "pred": float(mu[0]),
                "sigma": float(sigma[0])
            }

        # Derived physical variables
        if "log_vp_mmHg" in res:
            log_vp = res["log_vp_mmHg"]["pred"]
            res["vapor_pressure_mmHg"] = float(10 ** log_vp)
            res["vapor_pressure_Pa"] = float((10 ** log_vp) * 133.322)

        return res

    def save(self, output_path: Path):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, output_path)
        logger.info(f"Model saved to: {output_path}")

    @staticmethod
    def load(model_path: Path) -> MultiTaskEscapePredictor:
        return joblib.load(model_path)
