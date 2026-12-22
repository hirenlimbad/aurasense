#!/usr/bin/env python3
"""
Curate Real Human Observers from the Rockefeller / DREAM Olfaction Challenge (Keller et al., Science 2017).

Extracts empirical psychophysical ratings from 49 real human subjects across 476 molecules.
For each real human observer (and the consensus panel):
  1. Identifies top-rated molecules for core olfactory descriptors (Flower, Fruit, Sweet, Wood, Spices, Musky).
  2. Encodes their empirical exemplar molecules through frozen Stage 1 (Physics) and Stage 2 (Biological Manifold).
  3. Computes unit 64-D prototype centroids and Split Conformal calibration quantiles (alpha = 0.10, 90% coverage).
  4. Identifies documented empirical specific anosmias (molecules where cohort mean >= 65 but subject rating == 0).

Saves to: v3_stage3/data/dream_real_observers.pt
"""

import sys
import logging
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch

STAGE3_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = STAGE3_DIR.parent
STAGE1_DIR = PROJECT_ROOT / "v3_stage1"
STAGE2_DIR = PROJECT_ROOT / "v3_stage2"

for p in [PROJECT_ROOT, STAGE1_DIR, STAGE2_DIR, STAGE3_DIR]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pyrfume
from v3_stage3.models.user_semantic_engine import UserSemanticEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CurateDreamObservers")

TARGET_DESCRIPTORS = {
    "FLOWER": "Floral (Flower)",
    "FRUIT": "Fruity (Fruit)",
    "SWEET": "Sweet (Bakery/Gourmand)",
    "WOOD": "Woody (Wood)",
    "SPICES": "Spicy (Spices)",
    "MUSKY": "Musky (Musk/Fixative)"
}

FEATURED_SUBJECT_IDS = [1, 12, 29, 37, 42]


def safe_cid(cid_val) -> int:
    try:
        s = str(cid_val).strip()
        if s == "109-19-0":
            return 8038
        if s == "3796-70-1":
            return 1549778
        return int(float(s))
    except Exception:
        return 0


def curate_dream_observers():
    logger.info("=================================================================")
    logger.info("  CURATING REAL HUMAN OBSERVERS (KELLER ET AL. SCIENCE 2017)   ")
    logger.info("=================================================================")

    # 1. Load Keller 2016 archives via Pyrfume
    logger.info("Loading Keller 2016 behavior, stimuli, molecules, and subjects...")
    beh = pyrfume.load_data("keller_2016/behavior.csv")
    stim = pyrfume.load_data("keller_2016/stimuli.csv")
    mols = pyrfume.load_data("keller_2016/molecules.csv")
    subs = pyrfume.load_data("keller_2016/subjects.csv")

    stim_to_cid = {safe_cid(k): safe_cid(v) for k, v in zip(stim["Stimulus"], stim["CIDs"])}
    cid_to_smi = {safe_cid(k): v for k, v in zip(mols["CID"], mols["CanonicalSMILES"])}
    cid_to_name = {safe_cid(k): v for k, v in zip(mols["CID"], mols["OdorName"])}

    # Build subject demographic lookup
    sub_meta = {}
    for _, row in subs.iterrows():
        sid = int(row["Subjects"])
        sub_meta[sid] = {
            "subject_id": sid,
            "gender": str(row.get("Gender", "Unknown")),
            "age": int(row.get("Age", 0)) if pd.notna(row.get("Age")) else 0,
            "ethnicity": str(row.get("Ethnicity", "Unknown")),
            "race": str(row.get("Race", "Unknown"))
        }

    # Extract clean ratings for target descriptors
    beh_ratings = beh[beh["MeasurementValue"].isin(TARGET_DESCRIPTORS.keys())].copy()
    beh_ratings["Value"] = pd.to_numeric(beh_ratings["Value"], errors="coerce").fillna(0.0)

    # Intensity ratings for anosmia detection
    int_beh = beh[beh["MeasurementValue"] == "HOW STRONG IS THE SMELL?"].copy()
    int_beh["Intensity"] = pd.to_numeric(int_beh["Value"], errors="coerce").fillna(0.0)
    mean_cohort_intensity = int_beh.groupby("Stimulus")["Intensity"].mean()

    # 1b. Precompute cohort descriptor means/stds and 64-D embeddings for inverse psychophysical fitting
    cohort_desc_stats: Dict[str, Tuple[float, float]] = {}
    for raw_desc in TARGET_DESCRIPTORS:
        sub_df = beh_ratings[beh_ratings["MeasurementValue"] == raw_desc]
        subj_means = sub_df.groupby("Subject")["Value"].mean()
        cohort_desc_stats[raw_desc] = (float(subj_means.mean()), float(subj_means.std()) + 1e-6)

    DREAM_TO_COARSE = {
        "FLOWER": ["Floral Heart Note", "Rose / Rosy Note"],
        "FRUIT": ["Fruity Fresh Note"],
        "SWEET": ["Tonka / Coumarin Note", "Balsamic / Amber Note"],
        "WOOD": ["Woody Base Note"],
        "SPICES": ["Spicy Warm Note"],
        "MUSKY": ["Musky / Animalic Note"],
    }

    # 2. Initialize Stage 3 Engine (Frozen Stage 1 + Stage 2 + ZCA + Unified Perceptual Readout)
    logger.info("Initializing UserSemanticEngine with frozen Stage 1 & Stage 2 backbones...")
    engine = UserSemanticEngine(device="cpu")

    # Molecular encoding caches for high speed
    mol_encoding_cache: Dict[str, torch.Tensor] = {}
    mol_z64_cache: Dict[str, torch.Tensor] = {}

    def encode_molecule(smi: str, log_conc: float = -4.0) -> Optional[torch.Tensor]:
        if smi in mol_encoding_cache:
            return mol_encoding_cache[smi]
        try:
            z_64 = engine.encode_single_molecule(smi, log10_c_mucus=log_conc, m_ox=0.0)
            mol_z64_cache[smi] = z_64
            z_unit = engine.perceptual_readout(z_64)
            mol_encoding_cache[smi] = z_unit
            return z_unit
        except Exception:
            return None

    def encode_z64(smi: str, log_conc: float = -4.0) -> Optional[torch.Tensor]:
        if smi in mol_z64_cache:
            return mol_z64_cache[smi]
        encode_molecule(smi, log_conc=log_conc)
        return mol_z64_cache.get(smi)

    def fit_inverse_observer_profile(s_id: int) -> Tuple[torch.Tensor, float, Dict[str, float]]:
        """
        Decision 4: Tikhonov-Regularized Inverse Receptor Sensitivity Solver.
        Fits w_user in [0.25, 2.50]^64 from subject vs cohort intensity ratios across all DREAM stimuli,
        plus overall intensity_gain and 6-descriptor coarse family bias.
        """
        s_int_series = int_beh[int_beh["Subject"] == s_id].groupby("Stimulus")["Intensity"].mean()
        Z_rows: List[np.ndarray] = []
        r_diffs: List[float] = []
        ratios: List[float] = []

        for stim_id, subj_val in s_int_series.items():
            cohort_val = float(mean_cohort_intensity.get(stim_id, 0.0))
            if cohort_val < 5.0:
                continue
            cid = safe_cid(stim_to_cid.get(stim_id, 0))
            smi = cid_to_smi.get(cid)
            if not smi:
                continue
            z_64 = encode_z64(smi)
            if z_64 is None:
                continue
            ratio = (float(subj_val) + 10.0) / (cohort_val + 10.0)
            ratios.append(ratio)
            Z_rows.append(z_64.numpy())
            r_diffs.append(ratio - 1.0)

        if len(Z_rows) >= 15:
            Z_mat = np.stack(Z_rows, axis=0)  # (M, 64)
            y_vec = np.array(r_diffs, dtype=np.float32)
            alpha_reg = 15.0
            A = Z_mat.T @ Z_mat + alpha_reg * np.eye(64, dtype=np.float32)
            b = Z_mat.T @ y_vec
            delta_w = np.linalg.solve(A, b)
            w_user = torch.clamp(torch.from_numpy(1.0 + delta_w).float(), 0.25, 2.50)
            intensity_gain = float(np.clip(np.mean(ratios), 0.70, 1.35))
        else:
            w_user = torch.ones(64, dtype=torch.float32)
            intensity_gain = 1.0

        # Descriptor-level coarse family bias relative to cohort mean
        family_bias: Dict[str, float] = {}
        sub_desc_means = beh_ratings[beh_ratings["Subject"] == s_id].groupby("MeasurementValue")["Value"].mean()
        for raw_desc, coarse_list in DREAM_TO_COARSE.items():
            mu_c, std_c = cohort_desc_stats[raw_desc]
            subj_m = float(sub_desc_means.get(raw_desc, mu_c))
            z_pref = float(np.clip(((subj_m - mu_c) / std_c) * 0.35, -0.75, 0.75))
            for cname in coarse_list:
                family_bias[cname] = z_pref

        return w_user, intensity_gain, family_bias

    def build_calibrated_prototypes(raw_tags_dict: Dict[str, Any], alpha: float = 0.10) -> Dict[str, Any]:
        tag_names = list(raw_tags_dict.keys())
        if not tag_names:
            return {}

        final_tags = {}
        for name in tag_names:
            stack_embs = raw_tags_dict[name]["embs"]
            c_k = torch.nn.functional.normalize(stack_embs.mean(dim=0), p=2, dim=-1)
            mu_bg, sigma_bg, min_z_score, bg_bank = engine._empirical_stats_for_centroid(c_k)
            s_scores, q_hat = engine._build_mixture_calibration(
                embs_tensor=stack_embs,
                centroid=c_k,
                mu_bg=mu_bg,
                sigma_bg=sigma_bg,
                bg_bank=bg_bank,
                alpha=alpha,
            )

            final_tags[name] = {
                "tag_name": name,
                "raw_descriptor": raw_tags_dict[name]["raw_desc"],
                "centroid": c_k,
                "calibration_scores": s_scores,
                "q_hat": round(q_hat, 4),
                "mu_bg": mu_bg,
                "sigma_bg": sigma_bg,
                "min_z_score": round(min_z_score, 4),
                "exemplars": raw_tags_dict[name]["exemplars"][:6]
            }
        return final_tags

    curated_observers: Dict[str, Any] = {}

    # 3. Curate Consensus Panel (Mean of all 49 DREAM subjects)
    logger.info("Curating Observer: DREAM Consensus Panel (N=49 Judges)...")
    consensus_raw_tags = {}
    mean_desc_ratings = beh_ratings.groupby(["MeasurementValue", "Stimulus"])["Value"].mean().reset_index()

    for raw_desc, display_desc in TARGET_DESCRIPTORS.items():
        sub_desc = mean_desc_ratings[mean_desc_ratings["MeasurementValue"] == raw_desc].sort_values("Value", ascending=False)
        exemplars = []
        exemplar_embeddings = []

        for _, r in sub_desc.head(15).iterrows():
            cid = safe_cid(stim_to_cid.get(r["Stimulus"], 0))
            smi = cid_to_smi.get(cid)
            name = cid_to_name.get(cid, "Unknown")
            score = float(r["Value"])
            if smi and score >= 7.0:
                z_emb = encode_molecule(smi)
                if z_emb is not None:
                    exemplars.append({"cid": cid, "name": name, "smiles": smi, "empirical_score": score})
                    exemplar_embeddings.append(z_emb)

        if len(exemplar_embeddings) >= 3:
            consensus_raw_tags[display_desc] = {
                "raw_desc": raw_desc,
                "exemplars": exemplars,
                "embs": torch.stack(exemplar_embeddings, dim=0)
            }

    consensus_tags = build_calibrated_prototypes(consensus_raw_tags, alpha=0.10)

    curated_observers["dream_consensus_panel"] = {
        "observer_id": "dream_consensus_panel",
        "display_name": "DREAM Consensus Panel (Cohort Mean, N=49 Judges)",
        "demographics": {"gender": "Panel", "age": "Adults (mean ~35y)", "ethnicity": "Diverse", "cohort_size": 49},
        "tags": consensus_tags,
        "specific_anosmias": [],
        "receptor_sensitivity": torch.ones(64, dtype=torch.float32),
        "intensity_gain": 1.0,
        "family_bias": {},
    }

    # 4. Curate Individual Real Human Subjects
    for s_id in FEATURED_SUBJECT_IDS:
        meta = sub_meta.get(s_id, {"gender": "Unknown", "age": 0, "ethnicity": "Unknown"})
        s_name = f"Subject #{s_id:02d} ({meta['gender']}, {meta['age']}y - DREAM Cohort)"
        logger.info(f"Curating Observer: {s_name}...")

        sub_ratings = beh_ratings[beh_ratings["Subject"] == s_id]
        sub_raw_tags = {}

        for raw_desc, display_desc in TARGET_DESCRIPTORS.items():
            top_mols = sub_ratings[sub_ratings["MeasurementValue"] == raw_desc].sort_values("Value", ascending=False)
            exemplars = []
            exemplar_embeddings = []

            for _, r in top_mols.head(15).iterrows():
                cid = safe_cid(stim_to_cid.get(r["Stimulus"], 0))
                smi = cid_to_smi.get(cid)
                name = cid_to_name.get(cid, "Unknown")
                score = float(r["Value"])
                if smi and score >= 25.0:  # Real human endorsement threshold
                    z_emb = encode_molecule(smi)
                    if z_emb is not None:
                        exemplars.append({"cid": cid, "name": name, "smiles": smi, "empirical_score": score})
                        exemplar_embeddings.append(z_emb)

            if len(exemplar_embeddings) >= 2:
                sub_raw_tags[display_desc] = {
                    "raw_desc": raw_desc,
                    "exemplars": exemplars,
                    "embs": torch.stack(exemplar_embeddings, dim=0)
                }

        sub_tags = build_calibrated_prototypes(sub_raw_tags, alpha=0.10)

        # Identify documented specific anosmias for this real person
        s_int = int_beh[int_beh["Subject"] == s_id].groupby("Stimulus")["Intensity"].mean()
        int_diff = mean_cohort_intensity - s_int
        anosmic_stims = int_diff[int_diff >= 45.0].sort_values(ascending=False).head(3)

        anosmias = []
        for stim_id, drop_val in anosmic_stims.items():
            cid = safe_cid(stim_to_cid.get(stim_id, 0))
            anosmias.append({
                "stimulus_id": int(stim_id),
                "cid": cid,
                "molecule_name": cid_to_name.get(cid, "Unknown"),
                "cohort_intensity": round(float(mean_cohort_intensity.loc[stim_id]), 1),
                "subject_intensity": round(float(s_int.get(stim_id, 0.0)), 1),
                "drop": round(float(drop_val), 1)
            })

        w_user, intensity_gain, family_bias = fit_inverse_observer_profile(s_id)

        curated_observers[f"dream_subject_{s_id:02d}"] = {
            "observer_id": f"dream_subject_{s_id:02d}",
            "display_name": s_name,
            "demographics": meta,
            "tags": sub_tags,
            "specific_anosmias": anosmias,
            "receptor_sensitivity": w_user,
            "intensity_gain": intensity_gain,
            "family_bias": family_bias,
        }

    # 5. Save curated binary cache
    out_file = STAGE3_DIR / "data" / "dream_real_observers.pt"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(curated_observers, out_file)
    logger.info(f"\n✅ Successfully curated {len(curated_observers)} real human observers to: {out_file}")

    for obs_id, data in curated_observers.items():
        logger.info(f"  • {obs_id}: {data['display_name']} ({len(data['tags'])} empirical tags, {len(data['specific_anosmias'])} documented anosmias)")

    return curated_observers


if __name__ == "__main__":
    curate_dream_observers()
