#!/usr/bin/env python3
"""
Milestone 1.2 Training Script:
Trains the Volatile-Domain-Focused Multi-Task Escape Predictor.
Applies domain-specific filtering (MW <= 450, log_vp >= -8.0) to eliminate non-volatile outliers.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from escape_predictor import (
    TARGETS,
    DeterministicPhysicalRegressor,
    MoleculeFeaturizer,
    MultiTaskEscapePredictor,
    compute_clausius_prior,
    compute_yalkowsky_solid_correction,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TrainEscapePredictor")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "master_physical_escape_dataset.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def _load_opera_neutral_records(opera_zip: Path):
    """Loads clean neutral single-component MP, VP, and BP records from OPERA_Data.zip."""
    mp_map, vp_map, bp_map = {}, {}, {}
    if not opera_zip.exists():
        return mp_map, vp_map, bp_map

    with zipfile.ZipFile(opera_zip) as zf:
        if "MP_QR.sdf" in zf.namelist():
            with zf.open("MP_QR.sdf") as f:
                for m in Chem.ForwardSDMolSupplier(f):
                    if m is None:
                        continue
                    p = m.GetPropsAsDict()
                    if str(p.get("Salt_Solvent", "")).strip() not in ("", "nan", "None"):
                        continue
                    if "MP" not in p:
                        continue
                    try:
                        mp_val = float(p["MP"])
                    except Exception:
                        continue
                    if not (-150.0 <= mp_val <= 400.0) or Descriptors.MolWt(m) > 450.0:
                        continue
                    smi = Chem.MolToSmiles(m, isomericSmiles=False)
                    if "." in smi:
                        continue
                    mp_map[smi] = mp_val

        if "MP_2.9_update.csv" in zf.namelist():
            with zf.open("MP_2.9_update.csv") as f:
                df_u = pd.read_csv(f, low_memory=False)
                for _, r in df_u.iterrows():
                    if pd.notna(r.get("Salt_Solvent")) and str(r.get("Salt_Solvent")).strip() != "":
                        continue
                    if r.get("Number of connected components", 1) != 1:
                        continue
                    smi = str(r.get("Canonical_QSARr", ""))
                    val = r.get("value_point_estimate")
                    if not smi or pd.isna(val):
                        continue
                    mp_val = float(val)
                    if not (-150.0 <= mp_val <= 400.0):
                        continue
                    m = Chem.MolFromSmiles(smi)
                    if m is None or Descriptors.MolWt(m) > 450.0:
                        continue
                    can = Chem.MolToSmiles(m, isomericSmiles=False)
                    if "." not in can and can not in mp_map:
                        mp_map[can] = mp_val

        if "VP_QR.sdf" in zf.namelist():
            with zf.open("VP_QR.sdf") as f:
                for m in Chem.ForwardSDMolSupplier(f):
                    if m is None:
                        continue
                    p = m.GetPropsAsDict()
                    if str(p.get("Salt_Solvent", "")).strip() not in ("", "nan", "None"):
                        continue
                    if "LogVP" not in p:
                        continue
                    can = Chem.MolToSmiles(m, isomericSmiles=False)
                    if "." not in can:
                        vp_map[can] = float(p["LogVP"])

        if "BP_QR.sdf" in zf.namelist():
            with zf.open("BP_QR.sdf") as f:
                for m in Chem.ForwardSDMolSupplier(f):
                    if m is None:
                        continue
                    p = m.GetPropsAsDict()
                    if str(p.get("Salt_Solvent", "")).strip() not in ("", "nan", "None"):
                        continue
                    if "BP" not in p:
                        continue
                    can = Chem.MolToSmiles(m, isomericSmiles=False)
                    if "." not in can:
                        bp_map[can] = float(p["BP"])

    return mp_map, vp_map, bp_map


def train_production_predictor(csv_path: Path) -> MultiTaskEscapePredictor:
    predictor = MultiTaskEscapePredictor()
    logger.info(f"Loading master dataset from: {csv_path}")
    df = pd.read_csv(csv_path)

    # Load clean neutral OPERA MP/VP/BP records for melting-point modeling & salt-corruption hygiene
    opera_zip = csv_path.parent / "OPERA_Data.zip"
    opera_mp, opera_vp, opera_bp = _load_opera_neutral_records(opera_zip)
    logger.info(
        f"Loaded clean OPERA neutral records: MP={len(opera_mp)}, VP={len(opera_vp)}, BP={len(opera_bp)}"
    )

    # Load curated zero-leakage itr3 experimental musk & crystalline solid VP/MP records
    itr3_csv = csv_path.parent / "itr3_musks_crystalline_curated.csv"
    itr3_vp: Dict[str, float] = {}
    itr3_mp: Dict[str, float] = {}
    itr3_new_rows: List[Dict[str, Any]] = []
    if itr3_csv.exists():
        df_itr3 = pd.read_csv(itr3_csv)
        for _, r3 in df_itr3.iterrows():
            m3 = Chem.MolFromSmiles(str(r3["smiles"]))
            if m3 is None:
                continue
            c3 = Chem.MolToSmiles(m3, isomericSmiles=False)
            if pd.notna(r3.get("log_vp_mmHg")):
                itr3_vp[c3] = float(r3["log_vp_mmHg"])
            if pd.notna(r3.get("mp_celsius")):
                itr3_mp[c3] = float(r3["mp_celsius"])
                opera_mp[c3] = float(r3["mp_celsius"])
            itr3_new_rows.append({"smiles": c3, "name": str(r3.get("name", "")), "mw": float(Descriptors.MolWt(m3)), "log_vp_mmHg": r3.get("log_vp_mmHg")})
        logger.info(f"Loaded curated itr3 experimental records: VP={len(itr3_vp)}, MP={len(itr3_mp)}")

    # 1. Volatile Fragrance Domain Filter
    logger.info(f"Total raw molecules: {len(df)}")
    # Keep molecules that fall in the volatile/semi-volatile organic space (MW <= 450)
    domain_mask = (df["mw"] <= 450.0)
    df_domain = df[domain_mask].copy().reset_index(drop=True)
    # Append itr3 experimental VP compounds not yet present in df_domain
    if itr3_new_rows:
        existing_cans = set()
        for s0 in df_domain["smiles"]:
            m0 = Chem.MolFromSmiles(str(s0))
            if m0 is not None:
                existing_cans.add(Chem.MolToSmiles(m0, isomericSmiles=False))
        extra_records = []
        for nr in itr3_new_rows:
            if nr["smiles"] not in existing_cans and pd.notna(nr["log_vp_mmHg"]) and nr["mw"] <= 450.0:
                extra_records.append(nr)
                existing_cans.add(nr["smiles"])
        if extra_records:
            df_domain = pd.concat([df_domain, pd.DataFrame(extra_records)], ignore_index=True)
            logger.info(f"Appended {len(extra_records)} new itr3 experimental musk/crystalline VP compounds.")
    logger.info(f"Molecules within volatile domain (MW <= 450): {len(df_domain)}")

    # 2. Featurize + Bemis-Murcko scaffolds (and sanitize salt-mismatched / crystalline VP corruptions)
    logger.info("Extracting 217 RDKit continuous physical descriptors & Bemis-Murcko scaffolds...")
    start_t = time.time()
    X_all = []
    scaffolds_all = []
    can_smiles_all = []
    valid_mask = []
    n_vp_cleaned, n_bp_cleaned, n_itr3_cleaned = 0, 0, 0
    for idx, smi in enumerate(df_domain["smiles"]):
        mol = Chem.MolFromSmiles(str(smi))
        feat = predictor.featurizer.featurize_mol(mol) if mol is not None else None
        if feat is not None and mol is not None:
            can = Chem.MolToSmiles(mol, isomericSmiles=False)
            # Sanitize salt-stripped/CAS-mismatched rows (e.g., Undecene mapped to CCCCC)
            cur_vp = df_domain.at[idx, "log_vp_mmHg"]
            if can in opera_vp and pd.notna(cur_vp) and abs(float(cur_vp) - opera_vp[can]) > 1.0:
                df_domain.at[idx, "log_vp_mmHg"] = opera_vp[can]
                n_vp_cleaned += 1
                cur_vp = opera_vp[can]
            # Sanitize verified crystalline/fragrance VP discrepancies from itr3 (PubChem/Balk1999/Hoskovec2005)
            if can in itr3_vp and (pd.isna(cur_vp) or abs(float(cur_vp) - itr3_vp[can]) > 0.6):
                df_domain.at[idx, "log_vp_mmHg"] = itr3_vp[can]
                n_itr3_cleaned += 1
            cur_bp = df_domain.at[idx, "bp_celsius"]
            if can in opera_bp and pd.notna(cur_bp) and abs(float(cur_bp) - opera_bp[can]) > 60.0:
                df_domain.at[idx, "bp_celsius"] = opera_bp[can]
                n_bp_cleaned += 1
            X_all.append(feat)
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
            scaffolds_all.append(scaf if scaf else can)
            can_smiles_all.append(can)
            valid_mask.append(True)
        else:
            valid_mask.append(False)

    X_all = np.array(X_all, dtype=np.float32)
    scaffolds_all = np.array(scaffolds_all)
    df_valid = df_domain[valid_mask].reset_index(drop=True)
    logger.info(
        f"Successfully featurized {len(X_all)} molecules ({len(set(scaffolds_all))} unique scaffolds; "
        f"cleaned VP={n_vp_cleaned}, itr3_VP={n_itr3_cleaned}, BP={n_bp_cleaned}) in {time.time() - start_t:.1f}s."
    )

    # 3. Train bp_celsius & mp_celsius first so log_vp_mmHg gets strictly out-of-fold
    #    Clausius-Clapeyron + Prausnitz-Yalkowsky solid-fugacity thermodynamic priors
    bp_hat_all = None
    mp_hat_all = None
    for target in TARGETS:
        if target == "mp_celsius":
            if len(opera_mp) < 100:
                logger.warning("Skipping mp_celsius: insufficient OPERA MP records.")
                continue
            logger.info(f"--- Training Scaffold-CV Ensemble for 'mp_celsius' (N={len(opera_mp)}) ---")
            t_mp = time.time()
            # Reuse features already computed in X_all where available
            can_to_feat = {c: X_all[i] for i, c in enumerate(can_smiles_all)}
            X_mp_list, y_mp_list, scaf_mp_list, smi_mp_list = [], [], [], []
            for smi_mp, val_mp in opera_mp.items():
                if smi_mp in can_to_feat:
                    f_mp = can_to_feat[smi_mp]
                    mol_mp = Chem.MolFromSmiles(smi_mp)
                else:
                    mol_mp = Chem.MolFromSmiles(smi_mp)
                    f_mp = predictor.featurizer.featurize_mol(mol_mp) if mol_mp is not None else None
                if f_mp is None or mol_mp is None:
                    continue
                X_mp_list.append(f_mp)
                y_mp_list.append(val_mp)
                sc_mp = MurckoScaffold.MurckoScaffoldSmiles(mol=mol_mp)
                scaf_mp_list.append(sc_mp if sc_mp else smi_mp)
                smi_mp_list.append(smi_mp)
            X_mp = np.asarray(X_mp_list, dtype=np.float32)
            y_mp = np.asarray(y_mp_list, dtype=np.float32)
            scaf_mp = np.asarray(scaf_mp_list)
            logger.info(f"Featurized {len(X_mp)} MP molecules in {time.time() - t_mp:.1f}s.")
            m_mp = DeterministicPhysicalRegressor(
                target_name="mp_celsius",
                max_iter=500,
                learning_rate=0.05,
                min_samples_leaf=8,
                random_state=42,
            )
            oof_mp = m_mp.fit_scaffold_ensemble(X_mp, y_mp, scaf_mp, n_splits=5, tune_heavy=False)
            predictor.models["mp_celsius"] = m_mp
            # Build strictly OOF mp_hat_all for all molecules in df_valid
            oof_mp_lookup = {s: float(v) for s, v in zip(smi_mp_list, oof_mp)}
            mp_pred_all, _ = m_mp.predict(X_all)
            mp_hat_all = np.array(
                [oof_mp_lookup.get(c, float(mp_pred_all[i])) for i, c in enumerate(can_smiles_all)],
                dtype=np.float32,
            )
            continue

        subset_mask = df_valid[target].notna().values

        # Additional target-specific physical validation & thermodynamic filtering
        if target == "bp_celsius":
            # Filter non-realistic boiling points (keep 0°C to 500°C)
            subset_mask = subset_mask & (df_valid["bp_celsius"] >= 0.0) & (df_valid["bp_celsius"] <= 500.0)
        elif target == "log_vp_mmHg":
            # Filter extreme non-volatile / invalid entries (< -8.0 or > 4.0 log10 mmHg)
            subset_mask = subset_mask & (df_valid["log_vp_mmHg"] >= -8.0).values & (df_valid["log_vp_mmHg"] <= 4.0).values
            if bp_hat_all is not None:
                # Purge physically impossible high-VP outliers (e.g. Pa mislabeled as mmHg) violating Clausius-Clapeyron
                has_exp_bp = df_valid["bp_celsius"].notna().values & (df_valid["bp_celsius"].values >= 0.0) & (df_valid["bp_celsius"].values <= 500.0)
                bp_eff = np.where(has_exp_bp, df_valid["bp_celsius"].values, bp_hat_all)
                cc_upper = compute_clausius_prior(bp_eff) + 0.35
                bad_vp = subset_mask & (df_valid["log_vp_mmHg"].values > cc_upper)
                logger.info(f"Purged {int(bad_vp.sum())} thermodynamically inconsistent high-VP rows (Pa/elevated-T outliers).")
                subset_mask = subset_mask & (~bad_vp)

        n_samples = int(subset_mask.sum())
        if n_samples < 50:
            logger.warning(f"Skipping {target}: insufficient samples ({n_samples})")
            continue

        logger.info(f"--- Training Scaffold-CV Tuned Ensemble for '{target}' (N={n_samples}) ---")
        if target == "log_vp_mmHg" and bp_hat_all is not None and mp_hat_all is not None:
            cc_feat = compute_clausius_prior(bp_hat_all)
            yk_feat = (cc_feat + compute_yalkowsky_solid_correction(mp_hat_all)).astype(np.float32)
            X_full = np.column_stack([X_all, bp_hat_all, cc_feat, mp_hat_all, yk_feat]).astype(np.float32)
            X_t = X_full[subset_mask]
        elif target == "log_vp_mmHg" and bp_hat_all is not None:
            cc_feat = compute_clausius_prior(bp_hat_all)
            X_full = np.column_stack([X_all, bp_hat_all, cc_feat]).astype(np.float32)
            X_t = X_full[subset_mask]
        else:
            X_t = X_all[subset_mask]
        y_t = df_valid.loc[subset_mask, target].values.astype(np.float32)
        scaf_t = scaffolds_all[subset_mask]

        leaf_min = 6 if target in ("bp_celsius", "log_vp_mmHg") else 15
        n_iter = 500 if target in ("bp_celsius", "log_vp_mmHg") else 300
        lr = 0.05 if target in ("bp_celsius", "log_vp_mmHg") else 0.06
        m = DeterministicPhysicalRegressor(
            target_name=target,
            max_iter=n_iter,
            learning_rate=lr,
            min_samples_leaf=leaf_min,
            random_state=42
        )
        if target in ("bp_celsius", "log_vp_mmHg"):
            oof_t = m.fit_scaffold_ensemble(
                X_t,
                y_t,
                scaf_t,
                n_splits=5,
                tune_heavy=True,
            )
        else:
            m.fit(X_t, y_t)
            oof_t = None
        predictor.models[target] = m
        if target == "bp_celsius":
            bp_hat_all, _ = m.predict(X_all)
            # Use strictly out-of-fold BP predictions for molecules with experimental BP
            # to prevent in-sample BP overfitting from leaking into VP training.
            bp_hat_all = bp_hat_all.copy()
            bp_hat_all[subset_mask] = oof_t

    logger.info("All physical escape models trained successfully!")
    return predictor


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=str(DATA_PATH))
    parser.add_argument("--save", type=str, default=str(MODEL_DIR / "escape_predictor_multitask.joblib"))
    args = parser.parse_args()

    pred = train_production_predictor(Path(args.data))
    pred.save(Path(args.save))

    # Quick test on classic fragrance benchmarks
    test_cases = [
        ("Isoamyl Acetate (Top)", "CC(=O)OCCC(C)C", 0.75, 142.5),
        ("(R)-Limonene (Top)", "CC1=CC[C@@H](CC1)C(=C)C", 0.19, 176.0),
        ("Linalool (Heart)", "CC(=CCC[C@@](C)(C=C)O)C", -0.80, 197.5),
        ("2-Phenylethanol (Heart)", "c1ccccc1CCO", -1.06, 218.2),
        ("Geraniol (Heart)", "CC(C)=CCCC(C)=CCO", -1.52, 227.5),
        ("Eugenol (Heart-Base)", "COC1=C(C=CC(=C1)CC=C)O", -1.65, 253.2),
        ("Coumarin (Base)", "C1=CC=C2C(=C1)C=CC(=O)O2", -3.01, 301.7),
        ("Vanillin (Base)", "COC1=C(C=CC(=C1)C=O)O", -3.93, 285.0),
    ]

    print("\n" + "="*90)
    print(f"{'Molecule':24s} | {'Exp logVP':10s} | {'Pred logVP':10s} | {'Pred P (mmHg)':13s} | {'Exp BP':8s} | {'Pred BP':8s}")
    print("="*90)
    for name, smi, exp_vp, exp_bp in test_cases:
        res = pred.predict_molecule(smi)
        pred_vp = res["log_vp_mmHg"]["pred"]
        p_mmHg = res["vapor_pressure_mmHg"]
        pred_bp = res["bp_celsius"]["pred"]
        print(f"{name:24s} | {exp_vp:10.2f} | {pred_vp:10.2f} | {p_mmHg:13.4f} | {exp_bp:7.1f}°C | {pred_bp:7.1f}°C")
    print("="*90)
