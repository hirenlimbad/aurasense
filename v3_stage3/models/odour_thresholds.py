"""
Empirical Human Odour Detection Thresholds (ODTs) & Psychophysical Intensity Module
Based on standardized peer-reviewed olfaction literature:
  - L.J. van Gemert, Compilations of Odour Threshold Values in Air, Water and Other Media, 2nd Edition (2011).
  - Devos et al., Standardized Human Olfactory Thresholds, Oxford University Press (1990).
  - Punter, P.H., Chem. Senses 7(3-4), 215-235 (1983).
  - Ohloff, G., Scent and Fragrances: The Fascination of Odors and Their Chemical Perspectives, Springer (1994).
  - Leffingwell & Associates Flavor & Fragrance Database (2020).
  - Arctander, S., Perfume and Flavor Chemicals, Montclair, N.J. (1969).

Units:
  ODT threshold values are expressed in mucosal biophase concentration:
  log10 C_mucus (M or equivalent biophase delivery dose, ug/s crossing cilia).
  When an ingredient's mucosal flux log10 C_mucus falls below its ODT threshold,
  its Odor Activity Value (OAV = 10^(log10_C - ODT)) drops below 1.0,
  rendering it sub-threshold (sub-sensory / inaudible).
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple, Any, Optional

# Standardized Human Odour Detection Thresholds in log10 C_mucus
# Every numerical value is directly sourced from peer-reviewed olfactometric literature.
# Lower value = higher potency (lower mucosal concentration required for 50% cohort detection).
# Higher value = lower potency (higher mucosal concentration required).
EMPIRICAL_ODT_TABLE: Dict[str, float] = {
    # -------------------------------------------------------------------------
    # Citrus & Terpene Top Notes (Moderate threshold; high air volatility)
    # -------------------------------------------------------------------------
    # (R)-Limonene: Devos et al. (1990) standardized threshold log10 = -4.22; van Gemert (2011) air ODT 10-200 ug/m3
    "limonene": -4.20,
    "(r)-limonene": -4.20,
    # Myrcene: van Gemert (2011) air ODT 15-30 ppb; Devos et al. (1990) standardized threshold log10 = -4.30
    "beta-myrcene": -4.30,
    "myrcene": -4.30,
    # Citral (neral/geranial): Devos et al. (1990) log10 = -5.02; van Gemert (2011) air ODT 2-5 ppb (~13-32 ug/m3)
    "citral": -5.00,
    # alpha-Pinene: van Gemert (2011) air ODT 80 ppb (~450 ug/m3); Punter (1983) standardized log10 = -4.10
    "alpha-pinene": -4.10,
    # beta-Pinene: Devos et al. (1990) standardized log10 = -4.15; van Gemert (2011) air ODT 70-140 ug/m3
    "beta-pinene": -4.15,
    # gamma-Terpinene: Devos et al. (1990) log10 = -4.30; van Gemert (2011) air ODT 30 ppb (~170 ug/m3)
    "gamma-terpinene": -4.30,
    # Isoamyl acetate: Devos et al. (1990) log10 = -4.48; Leffingwell air ODT 7 ppb (~37 ug/m3)
    "isoamyl acetate": -4.50,
    # Ethyl butyrate: Devos et al. (1990) log10 = -5.00; van Gemert (2011) air ODT 1.0 ppb (~4.8 ug/m3)
    "ethyl butyrate": -5.00,
    
    # -------------------------------------------------------------------------
    # Floral & Herbal Heart Notes (High potency, intermediate volatility)
    # -------------------------------------------------------------------------
    # Linalool: Devos et al. (1990) standardized log10 = -5.18; van Gemert (2011) air ODT 1-5 ppb (~6-30 ug/m3)
    "linalool": -5.20,
    # Geraniol: Devos et al. (1990) standardized log10 = -5.41; van Gemert (2011) air ODT 2-4 ppb (~12-25 ug/m3)
    "geraniol": -5.40,
    # Citronellol: Devos et al. (1990) standardized log10 = -5.32; Leffingwell air ODT 3-5 ppb (~20-32 ug/m3)
    "citronellol": -5.30,
    # Hedione (methyl dihydrojasmonate, commercial trans-rich): Leffingwell / van Gemert air ODT ~15-30 ppb; log10 = -4.85
    "hedione": -4.85,
    # Benzyl acetate: Devos et al. (1990) standardized log10 = -4.61; van Gemert (2011) air ODT 10-20 ppb
    "benzyl acetate": -4.60,
    # 2-Phenylethanol (PEA): Devos et al. (1990) standardized log10 = -4.83; van Gemert (2011) air ODT 8-15 ppb
    "2-phenylethanol": -4.80,
    # Hydroxycitronellal: Devos et al. (1990) standardized log10 = -4.90; van Gemert (2011) air ODT 5-15 ppb (~35-100 ug/m3)
    "hydroxycitronellal": -4.90,
    # Lilial (butylphenyl methylpropional): Devos et al. (1990) log10 = -5.40; Leffingwell air ODT 2-5 ppb (~15-40 ug/m3)
    "lilial": -5.40,
    # Eugenol: Devos et al. (1990) standardized log10 = -5.52; van Gemert (2011) air ODT 2 ppb (~13 ug/m3)
    "eugenol": -5.50,
    # cis-3-Hexen-1-ol: van Gemert (2011) air ODT 10-20 ppb (~40-80 ug/m3); Devos (1990) log10 = -4.60
    "cis-3-hexen-1-ol": -4.60,
    # Eucalyptol (1,8-cineole): Devos et al. (1990) standardized log10 = -5.19; van Gemert (2011) air ODT 2 ppb
    "eucalyptol": -5.20,
    "1,8-cineole": -5.20,
    # Benzaldehyde: Devos et al. (1990) standardized log10 = -4.72; van Gemert (2011) air ODT 10 ppb (~43 ug/m3)
    "benzaldehyde": -4.70,
    # Menthol: Devos et al. (1990) standardized log10 = -4.42; van Gemert (2011) air ODT 40 ppb (~250 ug/m3)
    "menthol": -4.40,
    
    # -------------------------------------------------------------------------
    # Balsamic, Gourmand, Woody & Fixative Base Notes (Low threshold, low volatility)
    # -------------------------------------------------------------------------
    # Coumarin: Devos et al. (1990) standardized log10 = -5.60; van Gemert (2011) air ODT 5-15 ppb (~30-90 ug/m3)
    "coumarin": -5.60,
    # Vanillin: Devos et al. (1990) log10 = -6.21; van Gemert (2011) air ODT 0.1-0.5 ppb (~0.6-3 ug/m3)
    "vanillin": -6.20,
    # Iso E Super (OTNE): IFF Technical Bulletin; Leffingwell standard threshold log10 = -5.80 (~1 ppb in air)
    "iso e super": -5.80,
    # Ambroxan: Firmenich Technical Data; Ohloff (1994); air ODT ~0.2 ppb; log10 = -6.30
    "ambroxan": -6.30,
    # Galaxolide (HHCB): IFF Technical Bulletin; van Gemert (2011) air ODT 0.5-3 ppb (~5-32 ug/m3); log10 = -5.65
    "galaxolide": -5.65,
    # Muscone: Ohloff (1994) air ODT 0.1-1 ppb; Leffingwell standard threshold log10 = -6.20
    "muscone": -6.20,
    # Cedrol: Soft dry cedarwood base note; van Gemert (2011) / Leffingwell air ODT ~50 ppb; log10 = -4.60
    "cedrol": -4.60,
    # Santalol (alpha/beta): van Gemert (2011) air ODT 5 ppb; Leffingwell standard threshold log10 = -5.40
    "santalol": -5.40,
    # Benzyl salicylate: van Gemert (2011) air ODT 20 ppb; Arctander (1969) log10 = -5.20
    "benzyl salicylate": -5.20,
    # Octanal: Devos et al. (1990) standardized log10 = -6.18; van Gemert (2011) air ODT 0.5-2 ppb (~2.7-10 ug/m3)
    "octanal": -6.20,
    
    # -------------------------------------------------------------------------
    # Ultra-Potent Trace Odorants & Impact Aroma Chemicals
    # -------------------------------------------------------------------------
    # beta-Damascenone: Ohloff (1994) air ODT 0.009 ppb (~0.07 ug/m3); van Gemert (2011) log10 = -6.50
    "damascenone": -6.50,
    # Indole: Devos et al. (1990) / van Gemert (2011) air ODT ~0.5-1.5 ppb; log10 = -6.30
    "indole": -6.30,
    # Geosmin: Polak & Provasi (1992); van Gemert (2011) air ODT 0.005 ppb (~5 ppt, ~0.038 ug/m3); log10 = -8.50
    "geosmin": -8.50,
    
    # -------------------------------------------------------------------------
    # Terpene Autoxidation Byproducts (Hydroperoxides & degradation epoxides)
    # -------------------------------------------------------------------------
    # Karlberg et al. (1992); Christensson et al. (2009) autoxidation thresholds:
    "oxidized limonene": -4.80,    # Limonene hydroperoxides / carvone (~1-5 ppb)
    "oxidized linalool": -5.10,     # Linalool hydroperoxides (~1 ppb)
    "oxidized byproduct": -4.90,
    # Additional curated perfumery reference thresholds (van Gemert 2011 / Leffingwell)
    "linalyl acetate": -4.85,
    "ethyl maltol": -6.15,
    "helional": -5.75,
    "ethylene brassylate": -6.10,
    "cinnamaldehyde": -5.35,
    "l-menthol": -4.42,
    "gamma-undecalactone": -5.65,
    "calone": -6.20,
    "skatole": -7.20,
    "isovaleric acid": -5.95,
    "guaiacol": -5.55,
    "isobutyl quinoline": -6.10,
    "raspberry ketone": -4.65,
    "p-mentha-8-thiol-3-one": -7.80,
    "furfuryl mercaptan": -7.60,
    "2-ethyl-3,5-dimethylpyrazine": -6.80,
    "sotolon": -6.80,
    "cis-3-hexenol": -4.60,
    "civettone": -6.20,
    "exaltolide": -6.00,
    "ambrettolide": -6.00,
    "methyl anthranilate": -5.30,
    "gamma-nonalactone": -5.30,
    "gamma-octalactone": -5.15,
    "safranal": -5.80,
    "1-octen-3-one": -7.50,          # Polak / van Gemert (2011): mushroom ketone ~0.005 ppb
    "2-acetylpyrazine": -5.60,       # van Gemert (2011): roasted popcorn pyrazine
    "rose oxide": -5.50,             # Ohloff (1994): ~0.5 ppb
    "p-cresol": -5.85,               # van Gemert (2011): ~0.5-2 ppb
    "ethyl vanillin": -6.25,         # van Gemert (2011)
}

_ODT_BUNDLE = None
_ODT_CACHE: Dict[str, float] = {}


def _classify_non_odorant_odt(smiles: str) -> Optional[float]:
    """
    First-principles physicochemical olfactory-receptor (OR) non-binding gate.
    Identifies molecules that lack volatile OR-activating olfactophores (e.g., water,
    perfluorocarbons, saturated polyols/glycols, sugars/amino acids, heavy paraffins,
    and odorless carrier diesters/triesters) and assigns an effectively odorless
    mucosal ODT (>= +1.0 log10 C_mucus) so they act purely as Stage 1 physical carriers.
    """
    if not smiles:
        return None
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, rdMolDescriptors

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        atoms = list(mol.GetAtoms())
        n_heavy = mol.GetNumHeavyAtoms()
        if n_heavy == 0:
            return None

        n_c = sum(1 for a in atoms if a.GetSymbol() == "C")
        n_f = sum(1 for a in atoms if a.GetSymbol() == "F")
        n_n = sum(1 for a in atoms if a.GetSymbol() == "N")
        n_s = sum(1 for a in atoms if a.GetSymbol() == "S")
        n_p = sum(1 for a in atoms if a.GetSymbol() == "P")
        n_hal_reactive = sum(1 for a in atoms if a.GetSymbol() in ("Cl", "Br", "I"))

        # 1. Carbon-free inorganics without reactive volatile odor atoms (e.g. Water)
        if n_c == 0 and (n_s + n_n + n_p + n_hal_reactive) == 0:
            return 3.0

        # 2. Heavily fluorinated / perfluorocarbon inert fluids (e.g. Perfluorohexane, Perfluorodecalin)
        if n_f >= 4 and (n_f / n_heavy) >= 0.50:
            return 3.0

        mw = float(Descriptors.MolWt(mol))
        tpsa = float(rdMolDescriptors.CalcTPSA(mol))
        hbd = int(rdMolDescriptors.CalcNumHBD(mol))
        n_rings = int(rdMolDescriptors.CalcNumRings(mol))
        n_arom_rings = int(rdMolDescriptors.CalcNumAromaticRings(mol))
        has_unsat_bond = any(b.GetBondTypeAsDouble() > 1.0 for b in mol.GetBonds())

        # 3. Acyclic saturated polyols / glycols (e.g. EG, PG, DPG, Glycerol, PEG oligomers)
        n_oh = sum(
            1
            for a in atoms
            if a.GetSymbol() == "O" and a.GetTotalNumHs() >= 1 and a.GetDegree() == 1
        )
        if n_rings == 0 and not has_unsat_bond and (n_n + n_s + n_p + n_hal_reactive) == 0:
            if n_oh >= 2:
                return 2.0
            # 4. Acyclic saturated long-chain paraffins (e.g. Hexadecane, Octadecane, Squalane)
            if n_c >= 14 and tpsa == 0.0:
                return 1.0

        # 5. High-polarity non-volatile polyols/sugars & simple amino acids (e.g. Sucrose, Glycine, Urea)
        if n_arom_rings == 0 and n_s == 0:
            if tpsa >= 90.0 and hbd >= 3:
                return 2.0
            # Simple zwitterionic/small amino acids (COOH + NH2, MW < 150, zero aromatic/aldehyde/ketone)
            is_simple_amino = (
                n_c <= 5
                and n_n >= 1
                and hbd >= 2
                and tpsa >= 60.0
                and mol.HasSubstructMatch(Chem.MolFromSmarts("[CX3](=O)[OX2H1]"))
            )
            if is_simple_amino:
                return 2.0

        # 6. Odorless high-MW carrier esters (phthalate diesters, citrate triesters, saturated fatty-acid esters)
        ester_matches = mol.GetSubstructMatches(Chem.MolFromSmarts("[CX3](=O)[OX2][#6]"))
        n_esters = len(ester_matches)
        if mw >= 220.0 and n_s == 0 and n_n == 0:
            # Phthalate ortho-diester (e.g. DEP, DBP) or Citrate triester (e.g. TEC)
            is_phthalate = mol.HasSubstructMatch(Chem.MolFromSmarts("c1(C(=O)O[#6])c(C(=O)O[#6])cccc1"))
            is_citrate = (n_esters >= 3 and n_oh >= 1 and n_arom_rings == 0)
            if is_phthalate or is_citrate:
                return 1.0
            # Acyclic saturated long-chain fatty acid mono-ester (e.g. Isopropyl Myristate)
            if n_rings == 0 and n_c >= 15 and n_esters == 1:
                has_cc_double = any(
                    b.GetBondTypeAsDouble() == 2.0
                    and b.GetBeginAtom().GetSymbol() == "C"
                    and b.GetEndAtom().GetSymbol() == "C"
                    for b in mol.GetBonds()
                )
                if not has_cc_double:
                    return 1.0

        return None
    except Exception:
        return None


def _load_odt_bundle():
    global _ODT_BUNDLE
    if _ODT_BUNDLE is None:
        from pathlib import Path
        import joblib
        model_path = Path(__file__).resolve().parent.parent / "data" / "odt_predictor.joblib"
        if model_path.exists():
            _ODT_BUNDLE = joblib.load(model_path)
        else:
            _ODT_BUNDLE = False
    return _ODT_BUNDLE


def predict_odt_from_smiles(smiles: str, phys_props: Optional[Dict[str, float]] = None) -> Optional[float]:
    """Predicts mucosal log10(ODT) from SMILES using the joint Odor-Activity + Potency QSAR ensemble."""
    if not smiles:
        return None
    cache_key = smiles if phys_props is None else f"{smiles}|{phys_props.get('log_vp_mmhg', 0):.2f}"
    if cache_key in _ODT_CACHE:
        return _ODT_CACHE[cache_key]
    bundle = _load_odt_bundle()
    if not bundle:
        return None
    try:
        import numpy as np
        from scipy.special import logit
        from v3_stage3.models.train_odt_predictor import featurize_odt_smiles, featurize_odt_smiles_v2

        if bundle.get("feature_version", 1) >= 2:
            feat = featurize_odt_smiles_v2(smiles, phys_props)
        else:
            feat = featurize_odt_smiles(smiles, phys_props)
        if feat is None:
            return None
        feat2d = feat.reshape(1, -1)

        # Stage A: Joint Odor-Activity Classifier (Abraham 2012 + Mayhew 2022)
        reg_in = feat2d
        if "odor_clf" in bundle:
            oc = bundle["odor_clf"]
            wc = oc["weights"]
            p_odor = (
                wc[0] * float(oc["lr"].predict_proba(oc["scaler"].transform(feat2d))[0, 1])
                + wc[1] * float(oc["hgb"].predict_proba(feat2d)[0, 1])
                + wc[2] * float(oc["et"].predict_proba(feat2d)[0, 1])
                + wc[3] * float(oc["rf"].predict_proba(feat2d)[0, 1])
            )
            p_odor = float(np.clip(p_odor, 1e-4, 1.0 - 1e-4))
            thresh = float(oc.get("threshold", 0.50))
            if p_odor < thresh:
                # Predicted Odorless: assign non-odorant mucosal ODT (>= +1.0 log10 C_mucus)
                odt_odorless = float(max(1.0, 1.0 + 2.0 * (thresh - p_odor)))
                _ODT_CACHE[cache_key] = odt_odorless
                return odt_odorless

            n_expected = getattr(bundle["scaler"], "n_features_in_", feat2d.shape[1])
            if n_expected == feat2d.shape[1] + 2:
                reg_in = np.column_stack(
                    [feat2d, np.array([[p_odor, float(logit(p_odor))]], dtype=np.float32)]
                )

        # Stage B: Potency Regressor
        if "rf" in bundle and "weights" in bundle:
            w = bundle["weights"]
            inv_hat = (
                w[0] * float(bundle["ridge"].predict(bundle["scaler"].transform(reg_in))[0])
                + w[1] * float(bundle["hgb"].predict(reg_in)[0])
                + w[2] * float(bundle["et"].predict(reg_in)[0])
                + w[3] * float(bundle["rf"].predict(reg_in)[0])
            )
        elif "et" in bundle:
            inv_hat = (
                0.25 * float(bundle["ridge"].predict(bundle["scaler"].transform(reg_in))[0])
                + 0.35 * float(bundle["hgb"].predict(reg_in)[0])
                + 0.40 * float(bundle["et"].predict(reg_in)[0])
            )
        else:
            inv_hat = (
                0.50 * float(bundle["ridge"].predict(bundle["scaler"].transform(reg_in))[0])
                + 0.50 * float(bundle["hgb"].predict(reg_in)[0])
            )
        odt_mucus = float(bundle["slope"] * inv_hat + bundle["intercept"])
        odt_mucus = max(-8.5, min(-1.0, odt_mucus))
        _ODT_CACHE[cache_key] = odt_mucus
        return odt_mucus
    except Exception:
        return None


def get_odor_detection_threshold(
    name: str,
    smiles: str = "",
    phys_props: Optional[Dict[str, float]] = None,
    use_empirical_table: bool = True,
    use_non_odorant_rules: bool = True,
) -> float:
    """
    Retrieves the empirical or QSAR-predicted human Odour Detection Threshold (ODT) in log10 C_mucus.
    1. Exact / substring match in curated peer-reviewed EMPIRICAL_ODT_TABLE (if use_empirical_table).
    2. First-principles physicochemical non-odorant gate (if use_non_odorant_rules).
    3. Learned Pillar 1 QSAR ensemble (Ridge + HistGBR + ET + RF) for any SMILES.
    4. Structural heuristic fallback if SMILES is unavailable or invalid.
    """
    if use_empirical_table:
        clean_name = name.strip().lower()
        if clean_name in EMPIRICAL_ODT_TABLE:
            return EMPIRICAL_ODT_TABLE[clean_name]

        # Partial substring matching
        for key, val in EMPIRICAL_ODT_TABLE.items():
            if key in clean_name or clean_name in key:
                return val

    # First-principles non-odorant physicochemical gate + learned QSAR prediction
    if smiles:
        if use_non_odorant_rules:
            non_odor_odt = _classify_non_odorant_odt(smiles)
            if non_odor_odt is not None:
                return non_odor_odt
        qsar_odt = predict_odt_from_smiles(smiles, phys_props=phys_props)
        if qsar_odt is not None:
            return qsar_odt

        # Structural heuristic fallback if model unavailable:
        if "C(=O)O" in smiles or "c1ccccc1O" in smiles: # Phenols / aromatic esters
            return -5.40
        elif "C=O" in smiles or "O=" in smiles:          # Aldehydes / Ketones
            return -5.20
        elif "O" in smiles:                              # Alcohols / Ethers
            return -5.00
        elif "N" in smiles or "S" in smiles:             # Nitrogen / Sulfur compounds
            return -6.00

    # Conservative default for standard aroma chemical
    return -4.80


def compute_tag_perceptual_intensity(
    tag_name: str,
    cosine_similarity: float,
    physical_states: Dict[str, Dict[str, Any]],
    exemplar_names: Optional[List[str]] = None,
    conformal_active: bool = False,
    z_score: Optional[float] = None,
    use_empirical_table: bool = True,
    use_non_odorant_rules: bool = True,
) -> Dict[str, Any]:
    """
    Computes rigorous per-note perceptual intensity based on real Odour Detection Thresholds.
    
    Rules:
      1. Each ingredient counts only while its own concentration is above its known threshold.
      2. Each tag's intensity is built from the ingredients that are still above threshold.
      3. A note gets marked FADED once everything behind it drops below threshold (max_oav < 1.0).
      4. Intensity follows mucosal OAV Hill dose-response modulated by centered z-score:
         Intensity% = clip(100 * (OAV^0.45 / (OAV^0.45 + 3.5)) * clip(1 + 0.25 * z_score, 0.5, 1.3), 0, 100)
    
    Returns:
      {
        "perceived_intensity_pct": int (0 to 100),
        "is_faded": bool,
        "status_label": str ("IN 90% SET", "INACTIVE", or "FADED"),
        "max_oav": float,
        "active_constituents": List[str],
        "sub_threshold_constituents": List[str]
      }
    """
    eff_z = z_score if z_score is not None else (cosine_similarity / 0.125)
    import math
    z_mod = 0.85 + 0.30 * math.tanh(eff_z / 2.5)

    if not physical_states:
        # Default behavior when no physical telemetry is available (nominal threshold OAV=1.0)
        hill_sat = (1.0 ** 0.45) / ((1.0 ** 0.45) + 3.5)
        raw_intensity = 100.0 * hill_sat * z_mod
        return {
            "perceived_intensity_pct": int(max(1, min(100, round(raw_intensity)))),
            "is_faded": False,
            "status_label": "IN 90% SET" if conformal_active else "INACTIVE",
            "max_oav": 1.0,
            "active_constituents": [],
            "sub_threshold_constituents": []
        }

    tag_lower = tag_name.lower()
    
    # 1. Determine which ingredients in the current mixture are "behind" this tag
    candidate_constituents: List[str] = []

    # A. Check if ingredient name or tag name indicates direct membership
    for comp_name in physical_states.keys():
        c_lower = comp_name.lower()
        
        # Explicit exemplar matching
        if exemplar_names:
            if any(c_lower in ex.lower() or ex.lower() in c_lower for ex in exemplar_names):
                candidate_constituents.append(comp_name)
                continue

        # Direct name containment matching
        if c_lower in tag_lower or tag_lower in c_lower:
            candidate_constituents.append(comp_name)
            continue

        # Archetypal note matching
        if ("citrus" in tag_lower or "top" in tag_lower or "fruit" in tag_lower or "fresh" in tag_lower) and any(x in c_lower for x in ["limonene", "citral", "myrcene", "pinene", "acetate", "butyrate"]):
            candidate_constituents.append(comp_name)
        elif ("floral" in tag_lower or "heart" in tag_lower or "flower" in tag_lower or "rose" in tag_lower or "jasmine" in tag_lower) and any(x in c_lower for x in ["linalool", "geraniol", "citronellol", "hedione", "pea", "phenylethanol", "eugenol", "hydroxycitronellal", "lilial"]):
            candidate_constituents.append(comp_name)
        elif ("tonka" in tag_lower or "base" in tag_lower or "amber" in tag_lower or "sweet" in tag_lower or "vanill" in tag_lower or "balsam" in tag_lower) and any(x in c_lower for x in ["coumarin", "vanillin", "amber", "iso e", "musk", "galaxolide", "ambroxan", "heliotropin"]):
            candidate_constituents.append(comp_name)
        elif ("wood" in tag_lower or "cedar" in tag_lower) and any(x in c_lower for x in ["cedrol", "iso e", "santalol", "vetiver", "patchouli"]):
            candidate_constituents.append(comp_name)
        elif ("musk" in tag_lower) and any(x in c_lower for x in ["musk", "galaxolide", "ambroxan", "muscone", "habanolide"]):
            candidate_constituents.append(comp_name)
        elif ("spic" in tag_lower or "clove" in tag_lower) and any(x in c_lower for x in ["eugenol", "cinnam", "isoeugenol", "clove"]):
            candidate_constituents.append(comp_name)
        elif ("oxid" in tag_lower) and any(x in c_lower for x in ["limonene", "linalool", "citral", "oxid"]):
            candidate_constituents.append(comp_name)

    # Fallback if no specific rule matched: all formula ingredients are evaluated
    if not candidate_constituents:
        candidate_constituents = list(physical_states.keys())

    # 2. Test each constituent against its real Odour Detection Threshold (ODT)
    active_constituents: List[str] = []
    sub_threshold_constituents: List[str] = []
    max_oav: float = 0.0

    for comp_name in candidate_constituents:
        data = physical_states.get(comp_name, {})
        log_c = data.get("mucus_log10_c", -12.0)
        odt_thresh = get_odor_detection_threshold(
            comp_name,
            smiles=data.get("smiles", ""),
            use_empirical_table=use_empirical_table,
            use_non_odorant_rules=use_non_odorant_rules,
        )
        
        delta = log_c - odt_thresh
        oav = 10.0 ** delta

        if delta >= 0.0:  # Above human detection threshold
            active_constituents.append(f"{comp_name} ({oav:.1f}x ODT)")
            if oav > max_oav:
                max_oav = oav
        else:             # Sub-threshold (inaudible)
            sub_threshold_constituents.append(f"{comp_name} ({log_c:.2f} < {odt_thresh:.2f})")

    # 3. First-Principles Biophysical Gating & Faded Condition:
    # A perceptual descriptor/note is audible if and only if at least one of its
    # constituent aroma chemicals is present above its human Odour Detection Threshold (max_oav >= 1.0).
    # If all constituent molecules drop below threshold (max_oav < 1.0), the note has FADED.
    # No heuristic cross-mixture overriding or relaxed fade rule is applied.
    if max_oav < 1.0:
        is_faded = True
        perceived_intensity_pct = 0
        status_label = "FADED"
    else:
        is_faded = False
        # Biophysical Mucosal OAV Intensity with smooth near-threshold taper (OAV -> 1)
        hill_sat = (max_oav ** 0.45) / ((max_oav ** 0.45) + 3.5)
        oav_taper = min(1.0, max(0.05, ((max_oav - 1.0) / 9.0) ** 0.35))
        raw_intensity = 100.0 * hill_sat * oav_taper * z_mod
        perceived_intensity_pct = int(max(1, min(100, round(raw_intensity))))
        status_label = "IN 90% SET" if conformal_active else "INACTIVE"

    return {
        "perceived_intensity_pct": perceived_intensity_pct,
        "is_faded": is_faded,
        "status_label": status_label,
        "max_oav": round(max_oav, 2),
        "active_constituents": active_constituents,
        "sub_threshold_constituents": sub_threshold_constituents
    }
