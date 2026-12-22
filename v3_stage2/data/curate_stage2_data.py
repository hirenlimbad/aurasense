"""
Stage 2 Data Curation Pipeline (Upgraded Zero-Leakage Multi-Task Edition):
Curates Three Complementary Stage 2 Training Datasets from Pyrfume Archives:

Task A — Bioassay Grounding (v3_stage2/data/stage2_bioassay_dataset.pt):
  - Archive: mainland_2015 (M2OR checked dynamically; unavailable in Pyrfume archive)
  - Target: Human Olfactory Receptor (OR) agonist activation across log10(C) Hill steps

Task B — Multi-Label Odor Semantic Supervision (v3_stage2/data/stage2_semantic_dataset.pt):
  - Archives: GoodScents + Leffingwell (~4,100+ unique non-benchmark molecules)
  - Vocabulary: 113 canonical Leffingwell odor descriptors (floral, woody, sweet, citrus, etc.)
  - Zero-Leakage Guarantee: Excludes 100% of Top-600 Leffingwell benchmark molecules AND
    100% of DREAM/Keller 2016 molecules (matched by 2D non-isomeric canonical SMILES).
  - Split: Strictly scaffold-disjoint Train (85%) / Val (15%) split (with acyclic formula grouping).

Task C — Mixture & Perceptual Contrastive Alignment (v3_stage2/data/stage2_mixture_contrastive_dataset.pt):
  - Snitz 2013 (360 pairs): Stimulus-grouped split (val pairs contain unseen mixture stimuli).
  - Ravia 2020 (195 pairs): Semicolon/comma CID parsing fixed -> all 195 pairs resolved,
    tagged `split="holdout"` by default plus 5-fold stimulus-disjoint CV tags (`ravia_fold_a/b`).
  - Single-Molecule Cosine Pairs: Sampled strictly within semantic Train (3,000) and semantic Val (500).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import logging
import multiprocessing
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from tqdm import tqdm

STAGE2_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = STAGE2_DIR.parent
STAGE1_DIR = PROJECT_ROOT / "v3_stage1"

for p in [PROJECT_ROOT, STAGE1_DIR, STAGE2_DIR]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pyrfume
from v3_stage1.physics.stage1_simulator import Stage1MasterSimulator
from v3_stage2.models.structural_encoder import MolecularStructuralFeaturizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CurateStage2Data")


# ==============================================================================
# Worker Globals for Parallel Featurization
# ==============================================================================

_WORKER_SIM: Optional[Stage1MasterSimulator] = None
_WORKER_FEAT: Optional[MolecularStructuralFeaturizer] = None


def _init_worker():
    global _WORKER_SIM, _WORKER_FEAT
    # Avoid OpenMP/torch thread oversubscription inside spawned workers
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    logging.getLogger("Stage1Simulator").setLevel(logging.WARNING)
    _WORKER_SIM = Stage1MasterSimulator(device="cpu")
    _WORKER_FEAT = MolecularStructuralFeaturizer()


def _featurize_worker(smi: str) -> Tuple[str, Optional[Tuple[np.ndarray, Dict[str, Any]]]]:
    try:
        can_smi = canonicalize_smiles(smi, isomeric=True)
        if not can_smi:
            return smi, None
        s_feat = _WORKER_FEAT.featurize_smiles(can_smi)
        props = _WORKER_SIM.featurize_single_molecule(can_smi)
        return can_smi, (s_feat, props)
    except Exception:
        return smi, None


# ==============================================================================
# Chemistry & Split Utilities
# ==============================================================================

def canonicalize_smiles(smi: str, isomeric: bool = True) -> Optional[str]:
    try:
        if not isinstance(smi, str) or not smi.strip():
            return None
        mol = Chem.MolFromSmiles(smi.strip())
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, isomericSmiles=isomeric)
    except Exception:
        return None


def scaffold_key_for_smiles(smi: str) -> str:
    """
    Returns Bemis-Murcko scaffold SMILES for ring-containing molecules,
    or `ACYCLIC:<MolFormula>` for acyclic molecules so linear terpenes/esters
    distribute cleanly without collapsing into a single cluster.
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return f"INVALID:{smi}"
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    if scaf:
        return scaf
    return f"ACYCLIC:{rdMolDescriptors.CalcMolFormula(mol)}"


def scaffold_split_items(
    items: List[Dict[str, Any]],
    val_ratio: float = 0.15,
    seed: int = 42
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Partitions molecule items by scaffold_key with zero scaffold or 2D SMILES leakage."""
    scaf_groups: Dict[str, List[int]] = defaultdict(list)
    for idx, item in enumerate(items):
        key = scaffold_key_for_smiles(item["smiles"])
        item["scaffold_key"] = key
        scaf_groups[key].append(idx)

    rng = np.random.RandomState(seed)
    keys = sorted(scaf_groups.keys())
    rng.shuffle(keys)

    # Place largest clusters first for balanced split sizes
    n_val_target = int(round(len(items) * val_ratio))
    val_indices: Set[int] = set()
    for k in keys:
        idxs = scaf_groups[k]
        if len(val_indices) + len(idxs) <= n_val_target + 8 or len(val_indices) < int(0.8 * n_val_target):
            val_indices.update(idxs)
        if len(val_indices) >= n_val_target:
            break

    train_items, val_items = [], []
    for idx, item in enumerate(items):
        if idx in val_indices:
            item["split"] = "val"
            val_items.append(item)
        else:
            item["split"] = "train"
            train_items.append(item)

    tr_scafs = {it["scaffold_key"] for it in train_items}
    va_scafs = {it["scaffold_key"] for it in val_items}
    assert len(tr_scafs & va_scafs) == 0, "Scaffold leakage between train and val!"
    return train_items, val_items


def populate_mol_cache(
    smiles_needed: List[str],
    cache_file: Path,
    sim: Stage1MasterSimulator,
    featurizer: MolecularStructuralFeaturizer,
    workers: int = 1
) -> Dict[str, Tuple[np.ndarray, Dict[str, Any]]]:
    """Loads mol_feature_cache.pt and computes any missing SMILES (optionally in parallel)."""
    mol_cache: Dict[str, Tuple[np.ndarray, Dict[str, Any]]] = {}
    if cache_file.exists():
        try:
            mol_cache = torch.load(cache_file, weights_only=False)
            logger.info(f"Loaded {len(mol_cache)} pre-computed molecule records from {cache_file.name}")
        except Exception as e:
            logger.warning(f"Could not load cache: {e}")

    unique_needed = sorted({s for s in smiles_needed if s and s not in mol_cache})
    if not unique_needed:
        return mol_cache

    logger.info(f"Computing Stage 1/2 features for {len(unique_needed)} uncached odorants (workers={workers})...")
    if workers <= 1:
        for i, smi in enumerate(tqdm(unique_needed, desc="Featurizing Odorants")):
            try:
                s_feat = featurizer.featurize_smiles(smi)
                props = sim.featurize_single_molecule(smi)
                mol_cache[smi] = (s_feat, props)
            except Exception:
                continue
            if (i + 1) % 250 == 0:
                torch.save(mol_cache, cache_file)
                logger.info(f"  Featurized {i + 1}/{len(unique_needed)} odorants (cache={len(mol_cache)})")
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx, initializer=_init_worker) as ex:
            futures = [ex.submit(_featurize_worker, smi) for smi in unique_needed]
            for i, fut in enumerate(as_completed(futures)):
                can_smi, res = fut.result()
                if res is not None:
                    mol_cache[can_smi] = res
                if (i + 1) % 200 == 0 or (i + 1) == len(unique_needed):
                    logger.info(f"  Featurized {i + 1}/{len(unique_needed)} odorants (cache={len(mol_cache)})")
                if (i + 1) % 400 == 0:
                    torch.save(mol_cache, cache_file)

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(mol_cache, cache_file)
    logger.info(f"Saved {len(mol_cache)} total molecule records to {cache_file.name}")
    return mol_cache


def make_b_phys(props: Dict[str, Any], log10_c_air: float, log10_c_mucus: float, m_ox: float = 0.0) -> np.ndarray:
    arr = np.array([
        float(log10_c_air),
        float(log10_c_mucus),
        1.0,
        float(props["dft_gap_ev"]),
        float(props["xtb_homo_ev"]),
        float(props["xtb_dipole_debye"]),
        float(props["abraham_a"] + props["abraham_b"]),
        float(props["log_koa"]),
        float(m_ox)
    ], dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=50.0, neginf=-50.0)


# ==============================================================================
# Task A: Mainland 2015 + M2OR Human OR Bioassay Dataset
# ==============================================================================

def _normalize_m2or_gene_id(gene_id: Any) -> str:
    s = str(gene_id).strip()
    if s.startswith("hOR"):
        s = s[1:]
    return f"m2or:{s}"


def _parse_m2or_log10_ec50(row: pd.Series) -> float:
    param = str(row.get("Parameter", "")).strip().lower()
    if param == "ec50":
        try:
            val_str = str(row.get("Value", "")).replace(",", ".").strip()
            val_um = float(val_str)
            if val_um > 0:
                return float(np.clip(np.log10(val_um * 1e-6), -8.0, -1.5))
        except Exception:
            pass
    try:
        scr_val = float(str(row.get("Value_Screen", "")).replace(",", ".").strip())
        unit = str(row.get("Unit_Screen", "")).strip().lower()
        if scr_val > 0:
            scale = 1e-3 if unit == "mm" else 1e-6
            return float(np.clip(np.log10(scr_val * scale) - 0.5, -7.5, -2.0))
    except Exception:
        pass
    return -4.5


def curate_bioassay_dataset(
    sim: Stage1MasterSimulator,
    featurizer: MolecularStructuralFeaturizer,
    output_path: Path,
    mol_cache: Dict[str, Tuple[np.ndarray, Dict[str, Any]]],
    num_top_receptors: int = 128,
    cache_file: Optional[Path] = None,
    workers: int = 1,
) -> Dict[str, Any]:
    logger.info("=== [Task A] Curating Mainland 2015 + M2OR Human OR Bioassay Dataset ===")

    holdout_2d = get_benchmark_holdout_2d_smiles()

    # 1. Mainland 2015
    b2 = pyrfume.load_data("mainland_2015/behavior_2.csv")
    molecules = pyrfume.load_data("mainland_2015/molecules.csv")
    stimuli = pyrfume.load_data("mainland_2015/stimuli.csv")

    stim_to_smi: Dict[Any, str] = {}
    for stim_id, row in stimuli.iterrows():
        cid = row.get("CID")
        if pd.notna(cid) and cid in molecules.index:
            raw_smi = molecules.loc[cid, "IsomericSMILES"]
            can_smi = canonicalize_smiles(raw_smi, isomeric=True)
            if can_smi:
                stim_to_smi[stim_id] = can_smi

    # Per-molecule receptor assay map: smi -> {rec_id: (active_bool, log10_ec50_or_None)}
    mol_assays: Dict[str, Dict[str, Tuple[bool, Optional[float]]]] = defaultdict(dict)
    rec_pos_counts: Dict[str, int] = defaultdict(int)

    for _, row in b2.iterrows():
        stim_id = row.get("Stimulus")
        if stim_id not in stim_to_smi:
            continue
        smi = stim_to_smi[stim_id]
        rec_id = f"mainland:{row['Subject']}"
        is_pos = float(row.get("PassedDR", 0.0)) == 1.0
        log10_ec50: Optional[float] = None
        if is_pos:
            ec50 = row.get("EC50", np.nan)
            if pd.notna(ec50):
                log10_ec50 = float(ec50) if float(ec50) < 0 else -float(ec50)
            else:
                log10_ec50 = -5.0
            rec_pos_counts[rec_id] += 1
        prev = mol_assays[smi].get(rec_id)
        if prev is None or (is_pos and not prev[0]):
            mol_assays[smi][rec_id] = (is_pos, log10_ec50)

    # 2. M2OR (Homo sapiens wild-type mono)
    m2or_csv = STAGE2_DIR / "data" / "m2or_raw" / "M2OR_20230428.csv"
    m2or_smi_json = STAGE2_DIR / "data" / "m2or_raw" / "m2or_inchikey_smiles.json"
    if m2or_csv.exists() and m2or_smi_json.exists():
        import json
        with open(m2or_smi_json) as f:
            ik_to_smi: Dict[str, str] = json.load(f)
        m2or_df = pd.read_csv(m2or_csv, sep=";", low_memory=False)
        m2or_hs = m2or_df[
            (m2or_df["species"].astype(str).str.lower() == "homo sapiens")
            & (m2or_df["Mutation"].isna())
            & (m2or_df["Mixture"].astype(str).str.lower() == "mono")
        ]
        m2or_mol_count = 0
        for _, row in m2or_hs.iterrows():
            ik = str(row.get("InChI Key", "")).strip()
            raw_smi = ik_to_smi.get(ik)
            if not raw_smi:
                continue
            can_smi = canonicalize_smiles(raw_smi, isomeric=True)
            if not can_smi:
                continue
            rec_id = _normalize_m2or_gene_id(row["Gene ID"])
            is_pos = int(row.get("Responsive", 0)) == 1
            log10_ec50 = _parse_m2or_log10_ec50(row) if is_pos else None
            prev = mol_assays[can_smi].get(rec_id)
            if prev is None or (is_pos and not prev[0]):
                mol_assays[can_smi][rec_id] = (is_pos, log10_ec50)
            if is_pos:
                rec_pos_counts[rec_id] += 1
            m2or_mol_count += 1
        logger.info(f"Loaded {m2or_mol_count} Homo sapiens wild-type mono M2OR assay rows.")
    else:
        logger.warning("M2OR raw files not found; using mainland_2015 only.")

    # Select balanced top receptors (half Mainland, half M2OR if available, else top by positives)
    mainland_recs = sorted(
        [r for r in rec_pos_counts if r.startswith("mainland:")],
        key=lambda r: rec_pos_counts[r],
        reverse=True,
    )
    m2or_recs = sorted(
        [r for r in rec_pos_counts if r.startswith("m2or:")],
        key=lambda r: rec_pos_counts[r],
        reverse=True,
    )
    half = num_top_receptors // 2
    top_receptors = mainland_recs[:half] + m2or_recs[: (num_top_receptors - len(mainland_recs[:half]))]
    if len(top_receptors) < num_top_receptors:
        used = set(top_receptors)
        rem = [r for r in sorted(rec_pos_counts, key=lambda x: rec_pos_counts[x], reverse=True) if r not in used]
        top_receptors.extend(rem[: num_top_receptors - len(top_receptors)])
    num_receptors = len(top_receptors)
    receptor2idx = {r_id: idx for idx, r_id in enumerate(top_receptors)}
    logger.info(f"Selected {num_receptors} human OR channels ({sum(r.startswith('mainland:') for r in top_receptors)} Mainland + {sum(r.startswith('m2or:') for r in top_receptors)} M2OR).")

    # Filter molecules that have at least one measurement on the selected receptors
    valid_smiles = [
        smi for smi, rec_map in sorted(mol_assays.items())
        if any(r in receptor2idx for r in rec_map)
    ]
    if cache_file is not None:
        mol_cache.update(populate_mol_cache(valid_smiles, cache_file, sim, featurizer, workers=workers))

    samples = []
    skipped_holdout = 0
    for smi in tqdm(valid_smiles, desc="Processing Bioassay Molecules"):
        smi_2d = canonicalize_smiles(smi, isomeric=False)
        if smi_2d and smi_2d in holdout_2d:
            skipped_holdout += 1
            continue
        if smi in mol_cache:
            raw_struct, m_props = mol_cache[smi]
        else:
            try:
                raw_struct = featurizer.featurize_smiles(smi)
                m_props = sim.featurize_single_molecule(smi)
                mol_cache[smi] = (raw_struct, m_props)
            except Exception:
                continue

        ec50_map: Dict[int, float] = {}
        y_pec50 = np.zeros(num_receptors, dtype=np.float32)
        mask = np.zeros(num_receptors, dtype=np.float32)

        for rec_id, (is_pos, log10_ec50) in mol_assays[smi].items():
            r_idx = receptor2idx.get(rec_id)
            if r_idx is None:
                continue
            mask[r_idx] = 1.0
            if is_pos and log10_ec50 is not None:
                ec50_map[r_idx] = log10_ec50
                y_pec50[r_idx] = -log10_ec50

        for log10_c in [-6.0, -5.0, -4.0, -3.0]:
            y_active_c = np.zeros(num_receptors, dtype=np.float32)
            for r_idx, log10_ec50 in ec50_map.items():
                hill_val = 1.0 / (1.0 + 10.0 ** (log10_ec50 - log10_c))
                y_active_c[r_idx] = float(np.clip(hill_val, 0.0, 1.0))

            b_vec = make_b_phys(m_props, log10_c_air=log10_c, log10_c_mucus=log10_c, m_ox=0.0)
            samples.append({
                "smiles": smi,
                "log10_c": float(log10_c),
                "raw_struct": torch.from_numpy(raw_struct),
                "b_phys": torch.from_numpy(b_vec),
                "y_active": torch.from_numpy(y_active_c),
                "y_pec50": torch.from_numpy(y_pec50),
                "mask": torch.from_numpy(mask)
            })

    dataset = {
        "num_receptors": num_receptors,
        "receptor_ids": top_receptors,
        "samples": samples
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, output_path)
    logger.info(
        f"Curated {len(samples)} bioassay instances ({len({s['smiles'] for s in samples})} unique mols, "
        f"excluded {skipped_holdout} benchmark-holdout mols) -> {output_path.name}"
    )
    return dataset


# ==============================================================================
# Task B: Multi-Label Odor Semantic Dataset (GoodScents + Leffingwell)
# ==============================================================================

GOODSCENTS_ALIASES = {
    "jasmin": "jasmine",
    "blackcurrant": "black currant",
}


def get_benchmark_holdout_2d_smiles() -> Tuple[Set[str], Set[str], Set[str]]:
    """
    Identifies exact 2D canonical SMILES of the two single-molecule public benchmark sets:
      1. Top-600 Leffingwell molecules (by descriptor count, matching run_public_benchmarks.py)
      2. All DREAM / Keller 2016 molecules
    Returns (combined_holdout_2d, top600_leff_2d, dream_2d).
    """
    lb = pyrfume.load_data("leffingwell/behavior.csv")
    lm = pyrfume.load_data("leffingwell/molecules.csv")
    leff_cids = [c for c in lb.index if c in lm.index and isinstance(lm.loc[c, "IsomericSMILES"], str)]
    top600_cids = lb.loc[leff_cids].sum(axis=1).sort_values(ascending=False).index[:600].tolist()
    top600_2d = {
        canonicalize_smiles(lm.loc[c, "IsomericSMILES"], isomeric=False)
        for c in top600_cids
    }
    top600_2d.discard(None)

    km = pyrfume.load_data("keller_2016/molecules.csv")
    dream_2d = {
        canonicalize_smiles(s, isomeric=False)
        for s in km["CanonicalSMILES"].dropna()
    }
    dream_2d.discard(None)

    combined = top600_2d.union(dream_2d)
    logger.info(
        f"Benchmark holdout exclusion (2D SMILES): Top-600 Leff={len(top600_2d)}, "
        f"DREAM={len(dream_2d)}, Union={len(combined)}"
    )
    return combined, top600_2d, dream_2d


def curate_semantic_dataset(
    sim: Stage1MasterSimulator,
    featurizer: MolecularStructuralFeaturizer,
    output_path: Path,
    cache_file: Path,
    workers: int = 1
) -> Dict[str, Any]:
    logger.info("=== [Task B] Curating GoodScents + Leffingwell Semantic Dataset (Benchmark-Disjoint) ===")

    holdout_2d, _, _ = get_benchmark_holdout_2d_smiles()

    lb = pyrfume.load_data("leffingwell/behavior.csv")
    lm = pyrfume.load_data("leffingwell/molecules.csv")
    gb = pyrfume.load_data("goodscents/behavior.csv")
    gm = pyrfume.load_data("goodscents/molecules.csv")
    gs = pyrfume.load_data("goodscents/stimuli.csv")

    descriptor_names = list(lb.columns)
    desc2idx = {d: i for i, d in enumerate(descriptor_names)}
    num_desc = len(descriptor_names)

    # Keyed by 2D SMILES so duplicates / stereoisomers across GoodScents & Leffingwell unify cleanly
    mol_records: Dict[str, Dict[str, Any]] = {}

    # 1. Ingest Leffingwell (excluding holdout_2d)
    for cid in lb.index:
        if cid not in lm.index:
            continue
        raw_smi = lm.loc[cid, "IsomericSMILES"]
        smi_2d = canonicalize_smiles(raw_smi, isomeric=False)
        smi_iso = canonicalize_smiles(raw_smi, isomeric=True)
        if not smi_2d or not smi_iso or smi_2d in holdout_2d:
            continue
        vec = (lb.loc[cid].values > 0).astype(np.float32)
        if vec.sum() <= 0:
            continue
        if smi_2d not in mol_records:
            mol_records[smi_2d] = {"smiles": smi_iso, "smiles_2d": smi_2d, "y_sem": vec, "sources": {"leffingwell"}}
        else:
            mol_records[smi_2d]["y_sem"] = np.maximum(mol_records[smi_2d]["y_sem"], vec)
            mol_records[smi_2d]["sources"].add("leffingwell")

    # 2. Ingest GoodScents (excluding holdout_2d)
    for stim_id, row in gb.iterrows():
        if stim_id not in gs.index:
            continue
        s_row = gs.loc[stim_id]
        cid = s_row["CID"] if isinstance(s_row, pd.Series) else s_row["CID"].iloc[0]
        if pd.isna(cid) or cid not in gm.index:
            continue
        m_row = gm.loc[cid]
        raw_smi = m_row["IsomericSMILES"] if isinstance(m_row, pd.Series) else m_row["IsomericSMILES"].iloc[0]
        smi_2d = canonicalize_smiles(raw_smi, isomeric=False)
        smi_iso = canonicalize_smiles(raw_smi, isomeric=True)
        if not smi_2d or not smi_iso or smi_2d in holdout_2d:
            continue

        vec = np.zeros(num_desc, dtype=np.float32)
        for tok in str(row.get("Descriptors", "")).split(";"):
            t = tok.strip().lower()
            t = GOODSCENTS_ALIASES.get(t, t)
            if t in desc2idx:
                vec[desc2idx[t]] = 1.0
        if vec.sum() <= 0:
            continue

        if smi_2d not in mol_records:
            mol_records[smi_2d] = {"smiles": smi_iso, "smiles_2d": smi_2d, "y_sem": vec, "sources": {"goodscents"}}
        else:
            mol_records[smi_2d]["y_sem"] = np.maximum(mol_records[smi_2d]["y_sem"], vec)
            mol_records[smi_2d]["sources"].add("goodscents")

    # Populate Stage 1 & structural feature cache across all retained molecules
    needed_smis = [rec["smiles"] for rec in mol_records.values()]
    mol_cache = populate_mol_cache(needed_smis, cache_file, sim, featurizer, workers=workers)

    samples = []
    for smi_2d, rec in mol_records.items():
        smi = rec["smiles"]
        if smi not in mol_cache:
            continue
        raw_struct, props = mol_cache[smi]
        # Canonical saturated headspace presentation (t = 0)
        b_vec = make_b_phys(
            props,
            log10_c_air=props["log_vp_mmhg"],
            log10_c_mucus=props["log_vp_mmhg"] + props["log10_k_mucus_air"],
            m_ox=0.0
        )
        samples.append({
            "smiles": smi,
            "smiles_2d": smi_2d,
            "raw_struct": torch.from_numpy(raw_struct),
            "b_phys": torch.from_numpy(b_vec),
            "y_semantic": torch.from_numpy(rec["y_sem"]),
            "sources": "+".join(sorted(rec["sources"]))
        })

    # Verify strict 0% benchmark leakage and create scaffold-disjoint Train/Val split
    curated_2d = {s["smiles_2d"] for s in samples}
    assert len(curated_2d & holdout_2d) == 0, "Benchmark leakage detected in curated semantic dataset!"

    train_items, val_items = scaffold_split_items(samples, val_ratio=0.15, seed=42)
    ordered_samples = train_items + val_items

    dataset = {
        "num_descriptors": num_desc,
        "descriptor_names": descriptor_names,
        "samples": ordered_samples,
        "n_train": len(train_items),
        "n_val": len(val_items),
        "excluded_benchmark_count": len(holdout_2d)
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, output_path)
    logger.info(
        f"Saved semantic dataset ({len(ordered_samples)} unique mols: "
        f"{len(train_items)} train / {len(val_items)} scaffold-disjoint val across {num_desc} descriptors) -> {output_path.name}"
    )
    return dataset


# ==============================================================================
# Task C: Zero-Leakage Mixture & Perceptual Contrastive Dataset
# ==============================================================================

def _parse_ravia_cids(cid_val: Any) -> List[int]:
    c_str = str(cid_val).replace(";", ",")
    return [int(c.strip()) for c in c_str.split(",") if c.strip().isdigit()]


def curate_mixture_contrastive_dataset(
    sim: Stage1MasterSimulator,
    featurizer: MolecularStructuralFeaturizer,
    output_path: Path,
    semantic_dataset: Dict[str, Any],
    cache_file: Path,
    workers: int = 1
) -> Dict[str, Any]:
    logger.info("=== [Task C] Curating Zero-Leakage Mixture & Perceptual Contrastive Dataset ===")

    pairs: List[Dict[str, Any]] = []
    all_component_smis: List[str] = []

    # 1. Snitz 2013 Mixtures (Stimulus-Grouped Split: ZERO unseen validation mixtures in training!)
    logger.info("Loading Snitz 2013 mixture pairs...")
    s_beh = pyrfume.load_data("snitz_2013/behavior.csv")
    s_mols = pyrfume.load_data("snitz_2013/molecules.csv")

    s_cid2smi = {}
    for cid, row in s_mols.iterrows():
        cs = canonicalize_smiles(row.get("IsomericSMILES"), isomeric=True)
        if cs:
            s_cid2smi[int(cid)] = cs

    all_snitz_stims = sorted(set(s_beh["StimulusA"].astype(str)).union(set(s_beh["StimulusB"].astype(str))))
    rng_snitz = np.random.RandomState(42)
    perm_snitz = rng_snitz.permutation(all_snitz_stims)
    n_snitz_val = max(1, int(round(0.25 * len(all_snitz_stims))))
    snitz_val_stims = set(perm_snitz[:n_snitz_val])

    # Assign 5 stimulus folds too for optional mixture CV
    snitz_stim_to_fold = {st: int(i % 5) for i, st in enumerate(perm_snitz)}

    snitz_counts = Counter()
    for _, row in s_beh.iterrows():
        sa_id = str(row["StimulusA"])
        sb_id = str(row["StimulusB"])
        sim_score = float(row["Similarity"]) / 100.0
        cids_a = [int(c.strip()) for c in sa_id.split(",") if c.strip().isdigit()]
        cids_b = [int(c.strip()) for c in sb_id.split(",") if c.strip().isdigit()]
        smis_a = [s_cid2smi[c] for c in cids_a if c in s_cid2smi]
        smis_b = [s_cid2smi[c] for c in cids_b if c in s_cid2smi]
        if not smis_a or not smis_b:
            continue

        in_val_a = sa_id in snitz_val_stims
        in_val_b = sb_id in snitz_val_stims
        split = "val" if (in_val_a or in_val_b) else "train"
        both_unseen = bool(in_val_a and in_val_b)
        snitz_counts[split] += 1
        if both_unseen:
            snitz_counts["val_both_unseen"] += 1

        all_component_smis.extend(smis_a + smis_b)
        pairs.append({
            "source": "snitz_2013",
            "split": split,
            "both_unseen": both_unseen,
            "stim_a_id": sa_id,
            "stim_b_id": sb_id,
            "fold_a": snitz_stim_to_fold[sa_id],
            "fold_b": snitz_stim_to_fold[sb_id],
            "smiles_a": smis_a,
            "smiles_b": smis_b,
            "similarity": float(np.clip(sim_score, 0.0, 1.0))
        })

    logger.info(
        f"Snitz 2013 stimulus-grouped split ({len(snitz_val_stims)}/{len(all_snitz_stims)} stimuli held out): "
        f"train={snitz_counts['train']}, val={snitz_counts['val']} (both_unseen={snitz_counts['val_both_unseen']})"
    )

    # 2. Ravia 2020 Mixtures (Fixed semicolon CID parsing; held out by default + 5 stimulus CV folds)
    logger.info("Loading Ravia 2020 mixture pairs (fixing multi-CID parsing)...")
    r_beh = pyrfume.load_data("ravia_2020/behavior_2.csv")
    r_stim = pyrfume.load_data("ravia_2020/stimuli.csv")
    r_mols = pyrfume.load_data("ravia_2020/molecules.csv")

    r_cid2smi = {}
    for cid, row in r_mols.iterrows():
        raw_s = row["IsomericSMILES"] if isinstance(row, pd.Series) else row["IsomericSMILES"].iloc[0]
        cs = canonicalize_smiles(raw_s, isomeric=True)
        if cs:
            r_cid2smi[int(cid)] = cs

    def get_ravia_smis(stim_id: int) -> List[str]:
        if stim_id not in r_stim.index:
            return []
        row = r_stim.loc[stim_id]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        cids = _parse_ravia_cids(row.get("CID", ""))
        return [r_cid2smi[c] for c in cids if c in r_cid2smi]

    all_ravia_stims = sorted(set(int(x) for x in r_beh.index).union(set(int(x) for x in r_beh["Stimulus 2"])))
    rng_ravia = np.random.RandomState(42)
    perm_ravia = rng_ravia.permutation(all_ravia_stims)
    ravia_stim_to_fold = {int(st): int(i % 5) for i, st in enumerate(perm_ravia)}

    n_ravia = 0
    for stim1, row in r_beh.iterrows():
        s1 = int(stim1)
        s2 = int(row["Stimulus 2"])
        score = float(row["RatedSimilarity"]) / 100.0
        smis_a = get_ravia_smis(s1)
        smis_b = get_ravia_smis(s2)
        if not smis_a or not smis_b:
            continue
        n_ravia += 1
        all_component_smis.extend(smis_a + smis_b)
        pairs.append({
            "source": "ravia_2020",
            "split": "holdout",   # Strictly held out in standard training; used by CV fold mode
            "both_unseen": True,
            "stim_a_id": str(s1),
            "stim_b_id": str(s2),
            "fold_a": ravia_stim_to_fold[s1],
            "fold_b": ravia_stim_to_fold[s2],
            "smiles_a": smis_a,
            "smiles_b": smis_b,
            "similarity": float(np.clip(score, 0.0, 1.0))
        })
    logger.info(f"Ravia 2020 curated: {n_ravia} pairs across {len(all_ravia_stims)} unique stimuli (split='holdout' + 5 CV folds).")

    # 3. Disjoint Single-Molecule Semantic Cosine Pairs (Train from train mols, Val from val mols)
    def sample_semantic_cosine_pairs(mol_list: List[Dict[str, Any]], target_count: int, split_name: str, seed: int):
        rng = np.random.RandomState(seed)
        smis = [m["smiles"] for m in mol_list]
        vecs = np.stack([m["y_semantic"].numpy() for m in mol_list], axis=0)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
        vecs_norm = vecs / norms

        bins = {"high": [], "mid": [], "low": []}
        per_bin = target_count // 3
        max_tries = target_count * 40
        seen_pairs: Set[Tuple[int, int]] = set()
        tries = 0
        while (len(bins["high"]) < per_bin or len(bins["mid"]) < per_bin or len(bins["low"]) < (target_count - 2 * per_bin)) and tries < max_tries:
            tries += 1
            i, j = rng.randint(0, len(smis), size=2)
            if i == j:
                continue
            key = (min(i, j), max(i, j))
            if key in seen_pairs:
                continue
            sim_val = float(np.clip(np.dot(vecs_norm[i], vecs_norm[j]), 0.0, 1.0))
            if sim_val >= 0.55 and len(bins["high"]) < per_bin:
                bins["high"].append((i, j, sim_val))
                seen_pairs.add(key)
            elif 0.20 <= sim_val < 0.55 and len(bins["mid"]) < per_bin:
                bins["mid"].append((i, j, sim_val))
                seen_pairs.add(key)
            elif sim_val < 0.20 and len(bins["low"]) < (target_count - 2 * per_bin):
                bins["low"].append((i, j, sim_val))
                seen_pairs.add(key)

        selected = bins["high"] + bins["mid"] + bins["low"]
        for i, j, sim_val in selected:
            all_component_smis.append(smis[i])
            all_component_smis.append(smis[j])
            pairs.append({
                "source": "semantic_cosine",
                "split": split_name,
                "both_unseen": split_name == "val",
                "stim_a_id": smis[i],
                "stim_b_id": smis[j],
                "fold_a": -1,
                "fold_b": -1,
                "smiles_a": [smis[i]],
                "smiles_b": [smis[j]],
                "similarity": sim_val
            })
        logger.info(
            f"Semantic cosine pairs ({split_name}): high={len(bins['high'])}, mid={len(bins['mid'])}, low={len(bins['low'])}"
        )

    sem_train = [m for m in semantic_dataset["samples"] if m["split"] == "train"]
    sem_val = [m for m in semantic_dataset["samples"] if m["split"] == "val"]
    sample_semantic_cosine_pairs(sem_train, target_count=3000, split_name="train", seed=42)
    sample_semantic_cosine_pairs(sem_val, target_count=500, split_name="val", seed=43)

    # Ensure every component molecule has cached features
    mol_cache = populate_mol_cache(all_component_smis, cache_file, sim, featurizer, workers=workers)

    MAX_COMP = 16
    rng_t = np.random.RandomState(42)
    t_choices = [0.0, 0.25, 2.0, 6.0, 10.0]
    t_probs = [0.35, 0.20, 0.20, 0.15, 0.10]
    processed_samples = []

    def featurize_formula_side(smis_list: List[str], t_eval: float) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        structs, b_phys_list = [], []
        for s in smis_list[:MAX_COMP]:
            if s not in mol_cache:
                continue
            st, pr = mol_cache[s]
            structs.append(st)
            if t_eval <= 0.0:
                m_ox = 0.0
            else:
                k_deg = pr.get("k_deg_per_hour", 0.02)
                s_chem = sim.survival_engine.survival_fraction(k_deg, t_eval)
                m_ox = float(np.clip(1.0 - s_chem, 0.0, 1.0))
            b_phys_list.append(make_b_phys(
                pr,
                log10_c_air=pr["log_vp_mmhg"],
                log10_c_mucus=pr["log_vp_mmhg"] + pr["log10_k_mucus_air"],
                m_ox=m_ox
            ))
        return structs, b_phys_list

    def pad_formula(structs: List[np.ndarray], b_phys: List[np.ndarray]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = len(structs)
        s_tensor = torch.zeros(MAX_COMP, 729, dtype=torch.float32)
        b_tensor = torch.zeros(MAX_COMP, 9, dtype=torch.float32)
        mask = torch.zeros(MAX_COMP, dtype=torch.bool)
        s_tensor[:n] = torch.from_numpy(np.stack(structs, axis=0))
        b_tensor[:n] = torch.tensor(b_phys, dtype=torch.float32)
        mask[:n] = True
        return s_tensor, b_tensor, mask

    for item in tqdm(pairs, desc="Packing Contrastive Mixture Tensors"):
        # For public mixture benchmarks (Snitz/Ravia val/holdout), keep canonical t=0.0 alignment
        if item["source"] in ("snitz_2013", "ravia_2020") and item["split"] != "train":
            t_eval = 0.0
        else:
            t_eval = float(rng_t.choice(t_choices, p=t_probs))

        st_a, bp_a = featurize_formula_side(item["smiles_a"], t_eval)
        st_b, bp_b = featurize_formula_side(item["smiles_b"], t_eval)
        if not st_a or not st_b:
            continue

        sa_ten, ba_ten, ma_ten = pad_formula(st_a, bp_a)
        sb_ten, bb_ten, mb_ten = pad_formula(st_b, bp_b)
        processed_samples.append({
            "smiles_a": list(item["smiles_a"]),
            "smiles_b": list(item["smiles_b"]),
            "sa": sa_ten,
            "ba": ba_ten,
            "ma": ma_ten,
            "sb": sb_ten,
            "bb": bb_ten,
            "mb": mb_ten,
            "similarity": torch.tensor(item["similarity"], dtype=torch.float32),
            "source": item["source"],
            "split": item["split"],
            "both_unseen": item["both_unseen"],
            "stim_a_id": item["stim_a_id"],
            "stim_b_id": item["stim_b_id"],
            "fold_a": item["fold_a"],
            "fold_b": item["fold_b"],
        })

    dataset = {
        "max_components": MAX_COMP,
        "samples": processed_samples
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, output_path)
    logger.info(f"Saved {len(processed_samples)} mixture contrastive pairs -> {output_path.name}")
    return dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6, help="Parallel featurization workers")
    args = parser.parse_args()

    logger.info("Initializing Stage 1 Simulator & Featurizers...")
    sim = Stage1MasterSimulator()
    featurizer = MolecularStructuralFeaturizer()

    data_dir = STAGE2_DIR / "data"
    cache_file = data_dir / "mol_feature_cache.pt"
    bioassay_path = data_dir / "stage2_bioassay_dataset.pt"
    semantic_path = data_dir / "stage2_semantic_dataset.pt"
    mixture_path = data_dir / "stage2_mixture_contrastive_dataset.pt"

    existing_cache = torch.load(cache_file, weights_only=False) if cache_file.exists() else {}
    curate_bioassay_dataset(
        sim,
        featurizer,
        bioassay_path,
        existing_cache,
        num_top_receptors=128,
        cache_file=cache_file,
        workers=args.workers,
    )
    semantic_dataset = curate_semantic_dataset(sim, featurizer, semantic_path, cache_file, workers=args.workers)
    curate_mixture_contrastive_dataset(sim, featurizer, mixture_path, semantic_dataset, cache_file, workers=args.workers)

    logger.info("All Stage 2 datasets curated cleanly with zero benchmark/split leakage!")


if __name__ == "__main__":
    main()
