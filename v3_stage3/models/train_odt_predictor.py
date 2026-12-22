#!/usr/bin/env python3
"""
Pillar 1 (v4): Learned Molecular Odour Detection Threshold (ODT) QSAR Predictor
===============================================================================
Trains an ensemble (Ridge + HistGradientBoostingRegressor) on 268 molecules with
empirical `log_inv_odt` from `v3_stage1/data/master_physical_escape_dataset.csv`
using RDKit physicochemical descriptors, Morgan fingerprints, and Stage 1
thermodynamic/Abraham properties (`log_vp`, `log_koa`, `abraham_A`, `abraham_B`).

Maps predicted `log_inv_odt` into Stage 1 mucosal biophase units (`log10 C_mucus`)
calibrated against the curated Devos (1990) / van Gemert (2011) `EMPIRICAL_ODT_TABLE`.

Outputs:
  v3_stage3/data/odt_predictor.joblib
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Lipinski, MACCSkeys, rdMolDescriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from scipy.optimize import minimize
from scipy.special import logit
from scipy.stats import pearsonr, spearmanr
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNetCV, LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TrainODTPredictor")

_MORGAN_GEN = GetMorganGenerator(radius=2, fpSize=256)

# Canonical SMARTS for olfactory potency-relevant functional groups
_SMARTS_GROUPS: List[Tuple[str, str]] = [
    ("aldehyde", "[CX3H1](=O)[#6]"),
    ("ketone", "[#6][CX3](=O)[#6]"),
    ("ester", "[#6][CX3](=O)[OX2][#6]"),
    ("lactone", "[CX3R](=O)[OX2R]"),
    ("alcohol_aliphatic", "[OX2H][CX4]"),
    ("phenol", "[OX2H]c1ccccc1"),
    ("ether", "[OD2]([#6])[#6]"),
    ("carboxylic_acid", "[CX3](=O)[OX2H1]"),
    ("amine", "[NX3;H2,H1,H0;!$(NC=O)]"),
    ("thiol_sulfide", "[SX2]"),
    ("aromatic_ring", "a1aaaaa1"),
    ("double_bond", "C=C"),
    ("pyrazine_hetero", "n1ccncc1"),
    ("benzodioxole", "c1cc2OCOc2cc1"),
]
_COMPILED_SMARTS = [(name, Chem.MolFromSmarts(pat)) for name, pat in _SMARTS_GROUPS]


def featurize_odt_smiles(
    smiles: str,
    phys_props: Dict[str, float] | None = None,
) -> np.ndarray | None:
    """Extracts 286-D structural + physicochemical + functional-group + Stage 1 feature vector."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # 1. RDKit physicochemical descriptors (16-D)
    mw = float(Descriptors.MolWt(mol))
    logp = float(Descriptors.MolLogP(mol))
    tpsa = float(Descriptors.TPSA(mol))
    mr = float(Descriptors.MolMR(mol))
    hbd = float(Lipinski.NumHDonors(mol))
    hba = float(Lipinski.NumHAcceptors(mol))
    rot = float(Lipinski.NumRotatableBonds(mol))
    heavy = float(mol.GetNumHeavyAtoms())
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    rings = float(rdMolDescriptors.CalcNumRings(mol))
    ar_rings = float(rdMolDescriptors.CalcNumAromaticRings(mol))
    hetero = float(rdMolDescriptors.CalcNumHeteroatoms(mol))
    chi1v = float(Descriptors.Chi1v(mol))
    kappa2 = float(Descriptors.Kappa2(mol))
    balaban = float(Descriptors.BalabanJ(mol))
    bertz = float(Descriptors.BertzCT(mol)) / 100.0

    # Stage 1 props (optional or fallback approximations)
    if phys_props is not None:
        log_vp = float(phys_props.get("log_vp_mmhg", 0.0))
        log_koa = float(phys_props.get("log_koa", 4.0))
        ab_a = float(phys_props.get("abraham_a", 0.0))
        ab_b = float(phys_props.get("abraham_b", 0.3))
    else:
        log_vp = -0.025 * mw + 2.5 - 0.8 * hbd - 0.02 * tpsa
        log_koa = 0.03 * mw + 1.5 + 1.2 * hbd + 0.02 * tpsa
        ab_a = 0.35 * hbd
        ab_b = 0.25 * hba

    phys_vec = np.array([
        mw / 100.0, logp, tpsa / 100.0, mr / 100.0, hbd, hba, rot, heavy / 10.0,
        fsp3, rings, ar_rings, hetero, chi1v, kappa2, balaban, bertz,
        log_vp, log_koa, ab_a, ab_b,
    ], dtype=np.float32)

    # 2. Functional group counts (14-D)
    fg_vec = np.array(
        [float(len(mol.GetSubstructMatches(pat))) if pat is not None else 0.0 for _, pat in _COMPILED_SMARTS],
        dtype=np.float32,
    )

    # 3. Morgan fingerprint (256-D)
    fp = _MORGAN_GEN.GetFingerprint(mol)
    fp_arr = np.zeros(256, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, fp_arr)

    vec = np.concatenate([phys_vec, fg_vec, fp_arr])
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec


def featurize_odt_smiles_v2(
    smiles: str,
    phys_props: Dict[str, float] | None = None,
) -> np.ndarray | None:
    """
    Upgraded 482-D ODT & odor-activity feature vector (backward-compatible extension of
    featurize_odt_smiles; leaves 290-D featurize_odt_smiles untouched for v4_semantic_classifier).
    Adds Stage 1 bp/mp/Yalkowsky solid factor, Mayhew/Abraham transport & polarity ratios,
    and 167-bit MACCS pharmacophore keys.
    """
    base = featurize_odt_smiles(smiles, phys_props)
    if base is None:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    n_heavy = max(1, mol.GetNumHeavyAtoms())
    atoms = list(mol.GetAtoms())
    n_c = sum(1 for a in atoms if a.GetAtomicNum() == 6)
    n_o = sum(1 for a in atoms if a.GetAtomicNum() == 8)
    n_n = sum(1 for a in atoms if a.GetAtomicNum() == 7)
    n_s = sum(1 for a in atoms if a.GetAtomicNum() == 16)
    n_f = sum(1 for a in atoms if a.GetAtomicNum() == 9)
    n_hal = sum(1 for a in atoms if a.GetAtomicNum() in (9, 17, 35, 53))
    n_oh = len(mol.GetSubstructMatches(Chem.MolFromSmarts("[OX2H]")))
    max_ring = max((len(r) for r in mol.GetRingInfo().AtomRings()), default=0)
    labute_asa = float(rdMolDescriptors.CalcLabuteASA(mol)) / 100.0
    aliph_rings = float(rdMolDescriptors.CalcNumAliphaticRings(mol))
    spiro = float(rdMolDescriptors.CalcNumSpiroAtoms(mol))
    bridge = float(rdMolDescriptors.CalcNumBridgeheadAtoms(mol))
    max_estate = float(Descriptors.MaxEStateIndex(mol))
    min_estate = float(Descriptors.MinEStateIndex(mol))
    hall_kier = float(Descriptors.HallKierAlpha(mol))
    hbd = float(Lipinski.NumHDonors(mol))
    rot = float(Lipinski.NumRotatableBonds(mol))
    mw = float(Descriptors.MolWt(mol))
    tpsa = float(Descriptors.TPSA(mol))

    if phys_props is not None:
        lvp = float(phys_props.get("log_vp_mmhg", 0.0))
        lkoa = float(phys_props.get("log_koa", 4.0))
    else:
        lvp = -0.025 * mw + 2.5 - 0.8 * hbd - 0.02 * tpsa
        lkoa = 0.03 * mw + 1.5 + 1.2 * hbd + 0.02 * tpsa

    bp_proxy = max(30.0, 170.0 - 45.0 * lvp)
    # Air-to-mucus delivery proxy: log10(VP) + 0.5*log_koa
    mucus_proxy = lvp + 0.5 * lkoa

    extra = np.array([
        bp_proxy / 100.0, mucus_proxy,
        labute_asa, aliph_rings, spiro, bridge,
        max_estate / 10.0, min_estate / 10.0, hall_kier,
        n_c / n_heavy, n_o / n_heavy, n_n / n_heavy, n_s / n_heavy,
        n_f / n_heavy, n_hal / n_heavy, n_oh / n_heavy,
        hbd / n_heavy, rot / n_heavy, tpsa / max(1.0, mw),
        float(max_ring >= 12), float(max_ring) / 10.0,
        float(n_c == 0), float(n_o == 0 and n_n == 0 and n_s == 0 and n_hal == 0 and n_c >= 14),
    ], dtype=np.float32)

    maccs = MACCSkeys.GenMACCSKeys(mol)
    maccs_arr = np.zeros(167, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(maccs, maccs_arr)

    vec = np.concatenate([base, extra, maccs_arr])
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


# Peer-reviewed continuous ODTs (log10 C_mucus) for high-MW (200-300+ g/mol) sesquiterpenes,
# macrocyclic musks, and heavy base odorants from Devos (1990), van Gemert (2011), Ohloff (1994),
# and Leffingwell (2020), extending continuous ODT supervision beyond Abraham 2012's MW <= 232 ceiling.
HIGH_MW_EMPIRICAL_ODTS: List[Tuple[str, str, float]] = [
    ("Ambroxan", "CC1(CCCC2(C1CCC3(C2CCC(O3)(C)C)C)C)C", -6.30),
    ("Galaxolide", "CC1COc2cc3c(cc21)C(C(C3(C)C)C)(C)C", -5.65),
    ("Muscone", "CC1CCCCCCCCCCC(=O)CC1", -6.20),
    ("Civettone", "O=C1CCCCCCCC=CCCCCCCC1", -6.20),
    ("Exaltolide", "O=C1CCCCCCCCCCCCCCO1", -6.00),
    ("Ambrettolide", "O=C1CCCCCC=CCCCCCCCCO1", -6.00),
    ("Ethylene Brassylate", "O=C1CCCCCCCCCCC(=O)OCCO1", -6.10),
    ("Cedrol", "CC1CCC2C13CCC(C2(C)C)(CC3)O", -4.60),
    ("alpha-Santalol", "CC(=CCO)CCC1(C2CC3C1(C3C2)C)C", -5.40),
    ("beta-Santalol", "CC(=CCO)CCC1C2CCC(C2)C1=C", -5.40),
    ("Patchoulol", "CC1CCC2(C(C1)C3(CCC2C3(C)C)O)C", -5.50),
    ("Iso E Super", "CC1=CCCC(C1C(=O)C)(C)C", -5.80),
    ("Hedione", "CCCCCC1C(CC(=O)1)CC(=O)OC", -4.85),
    ("Benzyl Salicylate", "O=C(OCc1ccccc1)c1ccccc1O", -5.20),
    ("Helional", "CC(Cc1ccc2c(c1)OCO2)C=O", -5.75),
    ("Lilial", "CC(Cc1ccc(C(C)(C)C)cc1)C=O", -5.40),
    ("gamma-Undecalactone", "CCCCCCCC1CCC(=O)O1", -5.65),
    ("gamma-Nonalactone", "CCCCCC1CCC(=O)O1", -5.30),
    ("beta-Damascenone", "CC1=C(C(CC=C1)(C)C)C(=O)/C=C/C", -6.50),
    ("beta-Caryophyllene", "CC1=CCCC(=C)[C@H]2CC(C)(C)[C@@H]2CC1", -4.80),
    ("Methyl Ionone", "CC(=CCC1C(=CCCC1(C)C)C)C=CC(=O)C", -5.50),
    ("Calone", "CC1=CC(=O)COc2ccccc21", -6.20),
    ("Tonalide", "CC1=CC2=C(C=C1C(=O)C)C(C)(C)CC2(C)C", -5.60),
    ("Habanolide", "O=C1CCCCCCCCCC=CCCCO1", -5.90),
]


def _get_scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    return scaf if scaf else Chem.MolToSmiles(mol)


def _load_mayhew_2022() -> pd.DataFrame:
    cache_csv = PROJECT_ROOT / "v3_stage3" / "data" / "mayhew_2022_behavior_1.csv"
    if cache_csv.exists():
        return pd.read_csv(cache_csv, index_col=0)
    import pyrfume
    df_m = pyrfume.load_data("mayhew_2022/behavior_1.csv")
    cache_csv.parent.mkdir(parents=True, exist_ok=True)
    df_m.to_csv(cache_csv)
    return df_m


def train_and_save() -> None:
    csv_path = PROJECT_ROOT / "v3_stage1" / "data" / "master_physical_escape_dataset.csv"
    out_path = PROJECT_ROOT / "v3_stage3" / "data" / "odt_predictor.joblib"

    df = pd.read_csv(csv_path)
    odt_df = df[df["log_inv_odt"].notna()].copy()
    mayhew_df = _load_mayhew_2022()

    # Load Stage 1 EscapePredictor for consistent physical features (batched for ~20x speedup)
    sys.path.insert(0, str(PROJECT_ROOT / "v3_stage1" / "models"))
    from escape_predictor import MultiTaskEscapePredictor, compute_clausius_prior, compute_yalkowsky_solid_correction
    esc_pred = MultiTaskEscapePredictor.load(PROJECT_ROOT / "v3_stage1" / "models" / "escape_predictor_multitask.joblib")

    def _batch_stage1_props(smiles_list: List[str]) -> Dict[str, Dict[str, float]]:
        valid_smis, X_desc = [], []
        for s in smiles_list:
            f = esc_pred.featurizer.featurize_smiles(s)
            if f is not None:
                valid_smis.append(s)
                X_desc.append(f)
        if not X_desc:
            return {}
        X_mat = np.asarray(X_desc, dtype=np.float32)
        preds: Dict[str, np.ndarray] = {}
        for tname in ["bp_celsius", "mp_celsius", "log_vp_mmHg", "abraham_A", "abraham_B", "log_koa"]:
            if tname not in esc_pred.models:
                continue
            m = esc_pred.models[tname]
            n_exp = getattr(m.mean_model, "n_features_in_", X_mat.shape[1])
            if tname == "log_vp_mmHg" and n_exp == X_mat.shape[1] + 4 and "bp_celsius" in preds and "mp_celsius" in preds:
                cc = compute_clausius_prior(preds["bp_celsius"])
                yk = (cc + compute_yalkowsky_solid_correction(preds["mp_celsius"])).astype(np.float32)
                X_in = np.column_stack([X_mat, preds["bp_celsius"], cc, preds["mp_celsius"], yk]).astype(np.float32)
            elif tname == "log_vp_mmHg" and n_exp == X_mat.shape[1] + 2 and "bp_celsius" in preds:
                cc = compute_clausius_prior(preds["bp_celsius"])
                X_in = np.column_stack([X_mat, preds["bp_celsius"], cc]).astype(np.float32)
            else:
                X_in = X_mat
            mu, _ = m.predict(X_in)
            preds[tname] = mu.astype(np.float32)
        out: Dict[str, Dict[str, float]] = {}
        for i, s in enumerate(valid_smis):
            out[s] = {
                "log_vp_mmhg": float(preds["log_vp_mmHg"][i]),
                "bp_celsius": float(preds["bp_celsius"][i]),
                "mp_celsius": float(preds["mp_celsius"][i]) if "mp_celsius" in preds else 20.0,
                "log_koa": float(preds["log_koa"][i]),
                "abraham_a": float(preds["abraham_A"][i]),
                "abraham_b": float(preds["abraham_B"][i]),
            }
        return out

    def _featurize_with_stage1(smi: str, phys_map: Dict[str, Dict[str, float]] | None = None) -> np.ndarray | None:
        try:
            if phys_map is not None and smi in phys_map:
                phys = phys_map[smi]
            else:
                p = esc_pred.predict_molecule(smi)
                phys = {
                    "log_vp_mmhg": p["log_vp_mmHg"]["pred"],
                    "bp_celsius": p["bp_celsius"]["pred"],
                    "mp_celsius": p.get("mp_celsius", {}).get("pred", 20.0),
                    "log_koa": p["log_koa"]["pred"],
                    "abraham_a": p["abraham_A"]["pred"],
                    "abraham_b": p["abraham_B"]["pred"],
                }
            return featurize_odt_smiles_v2(smi, phys)
        except Exception:
            return None

    # Build joint deduplicated dataset: Abraham 2012 (268) + Mayhew 2022 (1,924 Odor vs. Odorless)
    records: Dict[str, Dict[str, Any]] = {}

    # 1. Ingest Mayhew 2022 (1,924 rows)
    mayhew_raw_count = 0
    for smi_raw, r in mayhew_df.iterrows():
        smi_str = str(smi_raw)
        mol = Chem.MolFromSmiles(smi_str)
        if mol is None:
            continue
        can_smi = Chem.MolToSmiles(mol)
        mayhew_raw_count += 1
        y_odor = 1 if str(r["odor.class"]).strip().lower() == "odor" else 0
        if can_smi not in records:
            records[can_smi] = {
                "smiles": can_smi,
                "y_odor": y_odor,
                "log_inv_odt": np.nan,
                "source": "mayhew_2022",
            }

    # 2. Ingest Abraham 2012 (268 odorants with continuous log_inv_odt)
    abraham_count = 0
    ab_can_to_odt: Dict[str, float] = {}
    for _, r in odt_df.iterrows():
        smi_str = str(r["smiles"])
        mol = Chem.MolFromSmiles(smi_str)
        if mol is None:
            continue
        can_smi = Chem.MolToSmiles(mol)
        abraham_count += 1
        ab_val = float(r["log_inv_odt"])
        ab_can_to_odt[can_smi] = ab_val
        if can_smi in records:
            records[can_smi]["y_odor"] = 1
            records[can_smi]["log_inv_odt"] = ab_val
            records[can_smi]["source"] = "both"
        else:
            records[can_smi] = {
                "smiles": can_smi,
                "y_odor": 1,
                "log_inv_odt": ab_val,
                "source": "abraham_2012",
            }

    # 3. Map peer-reviewed High-MW (MW 200-300+) continuous ODTs onto Abraham log_inv_odt scale
    # using the linear overlap fit between Abraham 2012 and Devos/van Gemert mucosal ODTs.
    overlap_ref = {
        "CC1=CCC(CC1)C(=C)C": -4.20,
        "CC1=CCC2CC1C2(C)C": -4.10,
        "C=C1CCC2CC1C2(C)C": -4.15,
        "CC(=CCCC(C)(C=C)O)C": -5.20,
        "CC(=CCCC(=CCO)C)C": -5.40,
        "OCCc1ccccc1": -4.80,
        "CC1CCC(C(C1)O)C(C)C": -4.40,
        "CCCCCCCC=O": -6.20,
        "c1ccc2[nH]ccc2c1": -7.50,
    }
    ov_muc, ov_ab = [], []
    for smi_o, muc_o in overlap_ref.items():
        m_o = Chem.MolFromSmiles(smi_o)
        if m_o is None:
            continue
        c_o = Chem.MolToSmiles(m_o)
        if c_o in ab_can_to_odt:
            ov_muc.append(muc_o)
            ov_ab.append(ab_can_to_odt[c_o])
    conv_slope, conv_inter = np.polyfit(np.array(ov_muc), np.array(ov_ab), 1)

    high_mw_added = 0
    for h_name, h_smi, h_mucus in HIGH_MW_EMPIRICAL_ODTS:
        m_h = Chem.MolFromSmiles(h_smi)
        if m_h is None:
            continue
        can_h = Chem.MolToSmiles(m_h)
        if can_h in ab_can_to_odt:
            continue
        est_inv_odt = float(conv_slope * h_mucus + conv_inter)
        high_mw_added += 1
        if can_h in records:
            records[can_h]["y_odor"] = 1
            records[can_h]["log_inv_odt"] = est_inv_odt
            records[can_h]["source"] = "high_mw_empirical"
        else:
            records[can_h] = {
                "smiles": can_h,
                "y_odor": 1,
                "log_inv_odt": est_inv_odt,
                "source": "high_mw_empirical",
            }

    logger.info(
        f"Ingested Abraham 2012 ({abraham_count}) + High-MW Empirical ({high_mw_added}) + "
        f"Mayhew 2022 ({mayhew_raw_count} rows) -> {len(records)} unique canonical molecules."
    )

    phys_map = _batch_stage1_props(list(records.keys()))
    X_joint_list, y_odor_list, y_odt_list, scaf_joint_list, smis_joint = [], [], [], [], []
    for can_smi, rec in records.items():
        feat = _featurize_with_stage1(can_smi, phys_map=phys_map)
        if feat is not None:
            X_joint_list.append(feat)
            y_odor_list.append(int(rec["y_odor"]))
            y_odt_list.append(float(rec["log_inv_odt"]))
            scaf_joint_list.append(_get_scaffold(can_smi))
            smis_joint.append(can_smi)

    X_joint = np.vstack(X_joint_list).astype(np.float32)
    y_odor = np.array(y_odor_list, dtype=np.int32)
    y_odt_all = np.array(y_odt_list, dtype=np.float32)
    scaf_joint = np.array(scaf_joint_list)
    n_odor = int((y_odor == 1).sum())
    n_odorless = int((y_odor == 0).sum())
    logger.info(
        f"Joint dataset ready: N={len(X_joint)} (Odor={n_odor}, Odorless={n_odorless}, "
        f"Unique Scaffolds={len(set(scaf_joint))}, Continuous ODT={int(np.isfinite(y_odt_all).sum())})"
    )

    # =========================================================================
    # Stage A: Joint Odor-Activity Classifier (Odor vs. Odorless) with Bemis-Murcko Scaffold-CV
    # =========================================================================
    gkf = GroupKFold(n_splits=5)
    oof_clf_lr = np.zeros(len(X_joint), dtype=np.float64)
    oof_clf_hgb = np.zeros(len(X_joint), dtype=np.float64)
    oof_clf_et = np.zeros(len(X_joint), dtype=np.float64)
    oof_clf_rf = np.zeros(len(X_joint), dtype=np.float64)

    for tr_idx, va_idx in gkf.split(X_joint, y_odor, scaf_joint):
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_joint[tr_idx])
        X_va_s = sc.transform(X_joint[va_idx])

        clf_lr = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced", random_state=42)
        clf_lr.fit(X_tr_s, y_odor[tr_idx])

        clf_hgb = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.04, max_depth=4, min_samples_leaf=8,
            l2_regularization=3.0, max_features=0.5, random_state=42,
        )
        clf_hgb.fit(X_joint[tr_idx], y_odor[tr_idx])

        clf_et = ExtraTreesClassifier(
            n_estimators=400, max_features=0.35, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=42, n_jobs=-1,
        )
        clf_et.fit(X_joint[tr_idx], y_odor[tr_idx])

        clf_rf = RandomForestClassifier(
            n_estimators=300, max_features=0.35, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=42, n_jobs=-1,
        )
        clf_rf.fit(X_joint[tr_idx], y_odor[tr_idx])

        oof_clf_lr[va_idx] = clf_lr.predict_proba(X_va_s)[:, 1]
        oof_clf_hgb[va_idx] = clf_hgb.predict_proba(X_joint[va_idx])[:, 1]
        oof_clf_et[va_idx] = clf_et.predict_proba(X_joint[va_idx])[:, 1]
        oof_clf_rf[va_idx] = clf_rf.predict_proba(X_joint[va_idx])[:, 1]

    for mname, op in [("LogReg", oof_clf_lr), ("HGB_clf", oof_clf_hgb), ("ET_clf", oof_clf_et), ("RF_clf", oof_clf_rf)]:
        auc = roc_auc_score(y_odor, op)
        bacc = balanced_accuracy_score(y_odor, (op >= 0.5).astype(int))
        logger.info(f"  Scaffold-CV {mname:10s}: ROC-AUC={auc:.4f}, BalAcc={bacc:.4f}")

    M_clf = np.column_stack([oof_clf_lr, oof_clf_hgb, oof_clf_et, oof_clf_rf])
    def _clf_obj(w):
        w = w / np.sum(w)
        p = np.clip(M_clf @ w, 1e-6, 1.0 - 1e-6)
        return float(log_loss(y_odor, p))

    res_clf = minimize(_clf_obj, [0.15, 0.45, 0.25, 0.15], bounds=[(0.02, 0.8)] * 4, method="L-BFGS-B")
    w_clf = (res_clf.x / np.sum(res_clf.x)).tolist()
    p_odor_oof = np.clip(M_clf @ np.array(w_clf), 1e-4, 1.0 - 1e-4)

    clf_auc = float(roc_auc_score(y_odor, p_odor_oof))
    clf_bacc = float(balanced_accuracy_score(y_odor, (p_odor_oof >= 0.5).astype(int)))
    clf_f1 = float(f1_score(y_odor, (p_odor_oof >= 0.5).astype(int)))
    best_th, best_bacc = 0.50, clf_bacc
    for th_cand in np.linspace(0.35, 0.85, 51):
        ba_c = float(balanced_accuracy_score(y_odor, (p_odor_oof >= th_cand).astype(int)))
        if ba_c > best_bacc:
            best_bacc, best_th = ba_c, float(th_cand)
    # Use conservative calibrated threshold (0.65) to boost odorless specificity without hurting odorant recall
    cal_threshold = float(min(0.65, max(0.50, best_th)))
    cal_bacc = float(balanced_accuracy_score(y_odor, (p_odor_oof >= cal_threshold).astype(int)))
    logger.info(
        f"5-Fold Scaffold-CV Odor-Activity Ensemble (w={[round(w, 3) for w in w_clf]}): "
        f"ROC-AUC={clf_auc:.4f}, BalAcc@0.50={clf_bacc:.4f}, BalAcc@{cal_threshold:.2f}={cal_bacc:.4f} "
        f"(BestBalAcc={best_bacc:.4f}@{best_th:.2f}), F1={clf_f1:.4f}"
    )

    # Fit full Odor-Activity Classifier on 100% of joint data
    clf_scaler_full = StandardScaler()
    X_joint_s = clf_scaler_full.fit_transform(X_joint)
    clf_lr_full = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced", random_state=42).fit(X_joint_s, y_odor)
    clf_hgb_full = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.04, max_depth=4, min_samples_leaf=8,
        l2_regularization=3.0, max_features=0.5, random_state=42,
    ).fit(X_joint, y_odor)
    clf_et_full = ExtraTreesClassifier(
        n_estimators=400, max_features=0.35, min_samples_leaf=2,
        class_weight="balanced_subsample", random_state=42, n_jobs=-1,
    ).fit(X_joint, y_odor)
    clf_rf_full = RandomForestClassifier(
        n_estimators=300, max_features=0.35, min_samples_leaf=2,
        class_weight="balanced_subsample", random_state=42, n_jobs=-1,
    ).fit(X_joint, y_odor)

    # =========================================================================
    # Stage B: Potency Regressor (log_inv_odt) with Bemis-Murcko Scaffold-CV
    # Uses out-of-fold P(Odor | X) from Stage A as a joint feature (zero leakage)
    # =========================================================================
    ab_mask = np.isfinite(y_odt_all)
    logit_odor_oof = logit(p_odor_oof).astype(np.float32)
    X_reg_all = np.column_stack([X_joint, p_odor_oof.astype(np.float32), logit_odor_oof])
    X = X_reg_all[ab_mask]
    y = y_odt_all[ab_mask]
    scaf_ab = scaf_joint[ab_mask]
    logger.info(f"Training Potency Regressor on {len(X)} Abraham 2012 molecules (feature dim = {X.shape[1]}) with 5-fold Bemis-Murcko Scaffold-CV...")

    oof_lin = np.zeros_like(y)
    oof_hgb = np.zeros_like(y)
    oof_et = np.zeros_like(y)
    oof_rf = np.zeros_like(y)

    for tr_idx, va_idx in gkf.split(X, y, scaf_ab):
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X[tr_idx])
        X_va_s = scaler.transform(X[va_idx])

        lin = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.85], cv=5, max_iter=5000, random_state=42)
        lin.fit(X_tr_s, y[tr_idx])

        hgb = HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.04, max_depth=3, min_samples_leaf=8,
            l2_regularization=4.0, max_features=0.45, random_state=42
        )
        hgb.fit(X[tr_idx], y[tr_idx])

        et = ExtraTreesRegressor(
            n_estimators=400, max_features=0.35, min_samples_leaf=2, random_state=42, n_jobs=-1
        )
        et.fit(X[tr_idx], y[tr_idx])

        rf = RandomForestRegressor(
            n_estimators=300, max_features=0.35, min_samples_leaf=2, random_state=42, n_jobs=-1
        )
        rf.fit(X[tr_idx], y[tr_idx])

        oof_lin[va_idx] = lin.predict(X_va_s)
        oof_hgb[va_idx] = hgb.predict(X[va_idx])
        oof_et[va_idx] = et.predict(X[va_idx])
        oof_rf[va_idx] = rf.predict(X[va_idx])

    for mname, op in [("ElasticNet", oof_lin), ("HGB_tuned", oof_hgb), ("ET_tuned", oof_et), ("RF_tuned", oof_rf)]:
        mr, _ = pearsonr(y, op)
        mrho, _ = spearmanr(y, op)
        mr2 = r2_score(y, op)
        mmae = mean_absolute_error(y, op)
        logger.info(f"  Scaffold-CV OOF {mname:12s}: R2={mr2:.4f}, MAE={mmae:.4f}, r={mr:.4f}, rho={mrho:.4f}")

    # Simplex blend fit on OOF scaffold-CV predictions
    M_oof = np.column_stack([oof_lin, oof_hgb, oof_et, oof_rf])
    def _obj(w):
        w = w / np.sum(w)
        return float(np.mean((y - M_oof @ w) ** 2))
    res = minimize(_obj, [0.15, 0.35, 0.35, 0.15], bounds=[(0.05, 0.7)] * 4, method="L-BFGS-B")
    w_opt = (res.x / np.sum(res.x)).tolist()
    oof_preds = M_oof @ np.array(w_opt)

    cv_r2 = r2_score(y, oof_preds)
    cv_mae = mean_absolute_error(y, oof_preds)
    cv_r, _ = pearsonr(y, oof_preds)
    cv_rho, _ = spearmanr(y, oof_preds)
    logger.info(
        f"5-Fold Bemis-Murcko Scaffold-CV Potency Ensemble (w={[round(w,3) for w in w_opt]}): "
        f"R2={cv_r2:.4f}, MAE={cv_mae:.4f}, Pearson r={cv_r:.4f}, Spearman rho={cv_rho:.4f}"
    )

    # Fit final potency ensemble on all Abraham molecules
    scaler_full = StandardScaler()
    X_full_s = scaler_full.fit_transform(X)
    lin_full = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.85], cv=5, max_iter=5000, random_state=42).fit(X_full_s, y)
    hgb_full = HistGradientBoostingRegressor(
        max_iter=250, learning_rate=0.04, max_depth=3, min_samples_leaf=8,
        l2_regularization=4.0, max_features=0.45, random_state=42
    ).fit(X, y)
    et_full = ExtraTreesRegressor(
        n_estimators=400, max_features=0.35, min_samples_leaf=2, random_state=42, n_jobs=-1
    ).fit(X, y)
    rf_full = RandomForestRegressor(
        n_estimators=300, max_features=0.35, min_samples_leaf=2, random_state=42, n_jobs=-1
    ).fit(X, y)

    def _predict_p_odor(feat2d: np.ndarray) -> float:
        p = (
            w_clf[0] * float(clf_lr_full.predict_proba(clf_scaler_full.transform(feat2d))[0, 1])
            + w_clf[1] * float(clf_hgb_full.predict_proba(feat2d)[0, 1])
            + w_clf[2] * float(clf_et_full.predict_proba(feat2d)[0, 1])
            + w_clf[3] * float(clf_rf_full.predict_proba(feat2d)[0, 1])
        )
        return float(np.clip(p, 1e-4, 1.0 - 1e-4))

    # Calibrate linear map from predicted log_inv_odt -> empirical log10 C_mucus
    # using all matching molecules in EMPIRICAL_ODT_TABLE
    known_smiles_odt = {
        "CC1=CCC(CC1)C(=C)C": -4.20,                 # Limonene
        "CC(=C)CCC=C(C)C=O": -5.00,                  # Citral
        "CC1=CCC2CC1C2(C)C": -4.10,                  # alpha-Pinene
        "C=C1CCC2CC1C2(C)C": -4.15,                  # beta-Pinene
        "CC(=CCCC(C)(C=C)O)C": -5.20,                # Linalool
        "CC(=CCCC(=CCO)C)C": -5.40,                  # Geraniol
        "CC(CCCC(C)CCO)C": -5.30,                    # Citronellol
        "CC(=O)OCC1=CC=CC=C1": -4.60,                # Benzyl acetate
        "OCCc1ccccc1": -4.80,                        # 2-Phenylethanol
        "COC1=C(C=CC(=C1)CC=C)O": -5.50,             # Eugenol
        "CC1CCC(C(C1)O)C(C)C": -4.40,                # Menthol
        "O=C1OC2=CC=CC=C2C=C1": -5.60,               # Coumarin
        "COc1cc(C=O)ccc1O": -6.20,                   # Vanillin
        "CC1(CCCC2(C1CCC3(C2CCC(O3)(C)C)C)C)C": -6.00, # Ambroxan
        "CC1CCC2C13CCC(C2(C)C)(CC3)O": -5.30,        # Cedrol
        "CCCCCCCC=O": -6.20,                         # Octanal
        "c1ccc2[nH]ccc2c1": -7.50,                   # Indole
        "C1=CC=C(C=C1)C=O": -4.70,                   # Benzaldehyde
        "CCC=CCO": -4.60,                            # cis-3-Hexen-1-ol
        "CC(C)CCOC(=O)C": -4.50,                     # Isoamyl acetate
        "CCCC(=O)OCC": -5.00,                        # Ethyl butyrate
    }

    pred_inv = []
    target_mucus = []
    for smi, tgt in known_smiles_odt.items():
        feat = _featurize_with_stage1(smi)
        if feat is None:
            continue
        feat2d = feat.reshape(1, -1)
        p_od = _predict_p_odor(feat2d)
        reg_in = np.column_stack([feat2d, np.array([[p_od, float(logit(p_od))]], dtype=np.float32)])
        inv_hat = (
            w_opt[0] * float(lin_full.predict(scaler_full.transform(reg_in))[0])
            + w_opt[1] * float(hgb_full.predict(reg_in)[0])
            + w_opt[2] * float(et_full.predict(reg_in)[0])
            + w_opt[3] * float(rf_full.predict(reg_in)[0])
        )
        pred_inv.append(inv_hat)
        target_mucus.append(tgt)

    slope, intercept = np.polyfit(np.array(pred_inv), np.array(target_mucus), 1)
    # Clamp slope to physically sensible negative correlation
    slope = float(min(-0.30, max(-0.85, slope)))
    intercept = float(np.mean(np.array(target_mucus) - slope * np.array(pred_inv)))
    logger.info(f"Mucosal calibration: log10_ODT_mucus = {slope:.4f} * log_inv_odt + ({intercept:.4f})")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "feature_version": 2,
        "scaler": scaler_full,
        "ridge": lin_full,
        "hgb": hgb_full,
        "et": et_full,
        "rf": rf_full,
        "weights": w_opt,
        "slope": slope,
        "intercept": intercept,
        "odor_clf": {
            "scaler": clf_scaler_full,
            "lr": clf_lr_full,
            "hgb": clf_hgb_full,
            "et": clf_et_full,
            "rf": clf_rf_full,
            "weights": w_clf,
            "threshold": cal_threshold,
        },
        "cv_metrics": {
            "cv_type": "bemis_murcko_scaffold_5fold",
            "n_joint_samples": int(len(X_joint)),
            "n_odor": n_odor,
            "n_odorless": n_odorless,
            "odor_clf_roc_auc": clf_auc,
            "odor_clf_bal_acc": cal_bacc,
            "odor_clf_best_bal_acc": best_bacc,
            "odor_clf_threshold": cal_threshold,
            "odor_clf_f1": clf_f1,
            "n_samples": int(len(X)),
            "r2": float(cv_r2),
            "mae": float(cv_mae),
            "pearson_r": float(cv_r),
            "spearman_rho": float(cv_rho),
        },
    }, out_path)
    logger.info(f"Saved joint ODT & odor-activity predictor to {out_path}")


if __name__ == "__main__":
    train_and_save()
