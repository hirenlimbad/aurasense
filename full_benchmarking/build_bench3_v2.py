#!/usr/bin/env python3
"""
Builds and RDKit-validates `bench3_v2.json` (v2.1): the physically grounded 4-tier
Crossover Phase Benchmark (`tier1_pairs`, `tier2_pyramids`,
`tier3_comparative_laws`, `tier4_negative_controls`).

Every molecule is verified against its expected chemical formula and molecular
weight via RDKit, and every formula composition is verified to sum to 100.0%.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

BENCH_DIR = Path(__file__).resolve().parent
OUT_PATH = BENCH_DIR / "bench3_v2.json"

# PubChem / GoodScents / RDKit-verified molecule registry (49 molecules)
MOLECULES: Dict[str, Dict[str, Any]] = {
    "Ethanol": {
        "smiles": "CCO",
        "formula": "C2H6O",
        "mw": 46.07,
        "tgsc_h": 0.0,
        "broad": [],
        "is_carrier": True,
    },
    "Dipropylene Glycol": {
        "smiles": "CC(O)COCC(C)O",
        "formula": "C6H14O3",
        "mw": 134.18,
        "tgsc_h": 0.0,
        "broad": [],
        "is_carrier": True,
    },
    "Isopropyl Myristate": {
        "smiles": "CCCCCCCCCCCCCC(=O)OC(C)C",
        "formula": "C17H34O2",
        "mw": 270.46,
        "tgsc_h": 0.0,
        "broad": [],
        "is_carrier": True,
    },
    "Triethyl Citrate": {
        "smiles": "CCOC(=O)CC(O)(C(=O)OCC)CC(=O)OCC",
        "formula": "C12H20O7",
        "mw": 276.28,
        "tgsc_h": 0.0,
        "broad": [],
        "is_carrier": True,
    },
    "Ethyl Acetate": {
        "smiles": "CCOC(=O)C",
        "formula": "C4H8O2",
        "mw": 88.11,
        "tgsc_h": 1.5,
        "broad": ["Fruity Fresh Note"],
        "is_carrier": False,
    },
    "Ethyl Butyrate": {
        "smiles": "CCCC(=O)OCC",
        "formula": "C6H12O2",
        "mw": 116.16,
        "tgsc_h": 2.0,
        "broad": ["Fruity Fresh Note"],
        "is_carrier": False,
    },
    "Hexanal": {
        "smiles": "CCCCCC=O",
        "formula": "C6H12O",
        "mw": 100.16,
        "tgsc_h": 3.0,
        "broad": ["Green / Herbal Note", "Aldehydic / Sparkling Note"],
        "is_carrier": False,
    },
    "Isoamyl Acetate": {
        "smiles": "CC(=O)OCCC(C)C",
        "formula": "C7H14O2",
        "mw": 130.19,
        "tgsc_h": 4.0,
        "broad": ["Fruity Fresh Note"],
        "is_carrier": False,
    },
    "alpha-Pinene": {
        "smiles": "CC1=CCC2CC1C2(C)C",
        "formula": "C10H16",
        "mw": 136.24,
        "tgsc_h": 4.0,
        "broad": ["Green / Herbal Note", "Woody Base Note"],
        "is_carrier": False,
    },
    "Hexyl Acetate": {
        "smiles": "CCCCCCOC(=O)C",
        "formula": "C8H16O2",
        "mw": 144.21,
        "tgsc_h": 4.5,
        "broad": ["Fruity Fresh Note", "Green / Herbal Note"],
        "is_carrier": False,
    },
    "Myrcene": {
        "smiles": "CC(=CCCC(=C)C=C)C",
        "formula": "C10H16",
        "mw": 136.24,
        "tgsc_h": 5.0,
        "broad": ["Green / Herbal Note", "Citrus Top Note"],
        "is_carrier": False,
    },
    "Benzaldehyde": {
        "smiles": "C1=CC=C(C=C1)C=O",
        "formula": "C7H6O",
        "mw": 106.12,
        "tgsc_h": 6.0,
        "broad": ["Fruity Fresh Note", "Gourmand / Sweet Note", "Nutty / Pyrazine Note"],
        "is_carrier": False,
    },
    "d-Limonene": {
        "smiles": "CC1=CCC(CC1)C(=C)C",
        "formula": "C10H16",
        "mw": 136.24,
        "tgsc_h": 8.0,
        "broad": ["Citrus Top Note"],
        "is_carrier": False,
    },
    "gamma-Terpinene": {
        "smiles": "CC1=CCC(=CC1)C(C)C",
        "formula": "C10H16",
        "mw": 136.24,
        "tgsc_h": 8.0,
        "broad": ["Citrus Top Note", "Green / Herbal Note"],
        "is_carrier": False,
    },
    "Eucalyptol": {
        "smiles": "CC1(C2CCC(O1)(CC2)C)C",
        "formula": "C10H18O",
        "mw": 154.25,
        "tgsc_h": 8.0,
        "broad": ["Green / Herbal Note"],
        "is_carrier": False,
    },
    "Octanal": {
        "smiles": "CCCCCCCC=O",
        "formula": "C8H16O",
        "mw": 128.22,
        "tgsc_h": 8.0,
        "broad": ["Citrus Top Note", "Aldehydic / Sparkling Note"],
        "is_carrier": False,
    },
    "cis-3-Hexenol": {
        "smiles": r"CC/C=C\CCO",
        "formula": "C6H12O",
        "mw": 100.16,
        "tgsc_h": 8.0,
        "broad": ["Green / Herbal Note"],
        "is_carrier": False,
    },
    "Linalyl Acetate": {
        "smiles": "CC(=CCCC(C)(C=C)OC(=O)C)C",
        "formula": "C12H20O2",
        "mw": 196.29,
        "tgsc_h": 12.0,
        "broad": ["Citrus Top Note", "Floral Heart Note", "Green / Herbal Note"],
        "is_carrier": False,
    },
    "Nonanal": {
        "smiles": "CCCCCCCCC=O",
        "formula": "C9H18O",
        "mw": 142.24,
        "tgsc_h": 12.0,
        "broad": ["Aldehydic / Sparkling Note", "Citrus Top Note", "Floral Heart Note"],
        "is_carrier": False,
    },
    "L-Menthol": {
        "smiles": "C[C@@H]1CC[C@H]([C@@H](C1)O)C(C)C",
        "formula": "C10H20O",
        "mw": 156.27,
        "tgsc_h": 14.0,
        "broad": ["Green / Herbal Note"],
        "is_carrier": False,
    },
    "Decanal": {
        "smiles": "CCCCCCCCCC=O",
        "formula": "C10H20O",
        "mw": 156.27,
        "tgsc_h": 16.0,
        "broad": ["Citrus Top Note", "Aldehydic / Sparkling Note"],
        "is_carrier": False,
    },
    "Linalool": {
        "smiles": "CC(=CCCC(C)(C=C)O)C",
        "formula": "C10H18O",
        "mw": 154.25,
        "tgsc_h": 18.0,
        "broad": ["Floral Heart Note", "Citrus Top Note"],
        "is_carrier": False,
    },
    "Benzyl Acetate": {
        "smiles": "CC(=O)OCC1=CC=CC=C1",
        "formula": "C9H10O2",
        "mw": 150.18,
        "tgsc_h": 24.0,
        "broad": ["Floral Heart Note", "Fruity Fresh Note"],
        "is_carrier": False,
    },
    "Citral": {
        "smiles": "CC(=CCC/C(=C/C=O)/C)C",
        "formula": "C10H16O",
        "mw": 152.24,
        "tgsc_h": 24.0,
        "broad": ["Citrus Top Note"],
        "is_carrier": False,
    },
    "2-Phenylethanol": {
        "smiles": "OCCc1ccccc1",
        "formula": "C8H10O",
        "mw": 122.17,
        "tgsc_h": 24.0,
        "broad": ["Floral Heart Note", "Rose / Rosy Note"],
        "is_carrier": False,
    },
    "Citronellol": {
        "smiles": "CC(CCC=C(C)C)CCO",
        "formula": "C10H20O",
        "mw": 156.27,
        "tgsc_h": 36.0,
        "broad": ["Rose / Rosy Note", "Floral Heart Note"],
        "is_carrier": False,
    },
    "Geraniol": {
        "smiles": r"CC(=CCC/C(=C/CO)/C)C",
        "formula": "C10H18O",
        "mw": 154.25,
        "tgsc_h": 48.0,
        "broad": ["Rose / Rosy Note", "Floral Heart Note"],
        "is_carrier": False,
    },
    "Guaiacol": {
        "smiles": "COC1=CC=CC=C1O",
        "formula": "C7H8O2",
        "mw": 124.14,
        "tgsc_h": 48.0,
        "broad": ["Leather / Smoky Note", "Spicy Warm Note"],
        "is_carrier": False,
    },
    "Cinnamaldehyde": {
        "smiles": "C1=CC=C(C=C1)/C=C/C=O",
        "formula": "C9H8O",
        "mw": 132.16,
        "tgsc_h": 48.0,
        "broad": ["Spicy Warm Note"],
        "is_carrier": False,
    },
    "Beta-Caryophyllene": {
        "smiles": r"C/C/1=C\CCC(=C)[C@H]2CC([C@@H]2CC1)(C)C",
        "formula": "C15H24",
        "mw": 204.36,
        "tgsc_h": 48.0,
        "broad": ["Spicy Warm Note", "Woody Base Note"],
        "is_carrier": False,
    },
    "Eugenol": {
        "smiles": "COC1=C(C=CC(=C1)CC=C)O",
        "formula": "C10H12O2",
        "mw": 164.20,
        "tgsc_h": 72.0,
        "broad": ["Spicy Warm Note"],
        "is_carrier": False,
    },
    "Indole": {
        "smiles": "C1=CC=C2C(=C1)C=CN2",
        "formula": "C8H7N",
        "mw": 117.15,
        "tgsc_h": 100.0,
        "broad": ["Floral Heart Note", "Musky / Animalic Note"],
        "is_carrier": False,
    },
    "gamma-Undecalactone": {
        "smiles": "CCCCCCCC1CCC(=O)O1",
        "formula": "C11H20O2",
        "mw": 184.28,
        "tgsc_h": 120.0,
        "broad": ["Fruity Fresh Note", "Gourmand / Sweet Note"],
        "is_carrier": False,
    },
    "Beta-Ionone": {
        "smiles": "CC1=C(C(CCC1)(C)C)/C=C/C(=O)C",
        "formula": "C13H20O",
        "mw": 192.30,
        "tgsc_h": 140.0,
        "broad": ["Floral Heart Note", "Woody Base Note"],
        "is_carrier": False,
    },
    "Hedione": {
        "smiles": "CCCCCC1C(CCC1=O)CC(=O)OC",
        "formula": "C13H22O3",
        "mw": 226.32,
        "tgsc_h": 180.0,
        "broad": ["Floral Heart Note"],
        "is_carrier": False,
    },
    "Ethyl Maltol": {
        "smiles": "CCC1=C(C(=O)C=CO1)O",
        "formula": "C7H8O3",
        "mw": 140.14,
        "tgsc_h": 200.0,
        "broad": ["Gourmand / Sweet Note"],
        "is_carrier": False,
    },
    "Piperonal": {
        "smiles": "C1OC2=C(O1)C=C(C=C2)C=O",
        "formula": "C8H6O3",
        "mw": 150.13,
        "tgsc_h": 240.0,
        "broad": ["Gourmand / Sweet Note", "Floral Heart Note", "Tonka / Coumarin Note"],
        "is_carrier": False,
    },
    "Cashmeran": {
        "smiles": "CC1C(C2=C(C1(C)C)C(=O)CCC2)(C)C",
        "formula": "C14H22O",
        "mw": 206.33,
        "tgsc_h": 250.0,
        "broad": ["Woody Base Note", "Musky / Animalic Note", "Balsamic / Amber Note"],
        "is_carrier": False,
    },
    "Cedrol": {
        "smiles": "C[C@@H]1CC[C@@H]2[C@]13CC[C@@]([C@H](C3)C2(C)C)(C)O",
        "formula": "C15H26O",
        "mw": 222.37,
        "tgsc_h": 300.0,
        "broad": ["Woody Base Note"],
        "is_carrier": False,
    },
    "Patchoulol": {
        "smiles": "CC1CCC2(C)C3CCC(C)(C2C1)C3(C)O",
        "formula": "C15H26O",
        "mw": 222.37,
        "tgsc_h": 350.0,
        "broad": ["Earthy / Patchouli Note", "Woody Base Note"],
        "is_carrier": False,
    },
    "Coumarin": {
        "smiles": "C1=CC=C2C(=C1)C=CC(=O)O2",
        "formula": "C9H6O2",
        "mw": 146.14,
        "tgsc_h": 380.0,
        "broad": ["Tonka / Coumarin Note", "Gourmand / Sweet Note"],
        "is_carrier": False,
    },
    "Vanillin": {
        "smiles": "COC1=C(C=CC(=C1)C=O)O",
        "formula": "C8H8O3",
        "mw": 152.15,
        "tgsc_h": 400.0,
        "broad": ["Gourmand / Sweet Note", "Balsamic / Amber Note"],
        "is_carrier": False,
    },
    "Ethyl Vanillin": {
        "smiles": "CCOc1cc(C=O)ccc1O",
        "formula": "C9H10O3",
        "mw": 166.18,
        "tgsc_h": 400.0,
        "broad": ["Gourmand / Sweet Note", "Balsamic / Amber Note"],
        "is_carrier": False,
    },
    "alpha-Santalol": {
        "smiles": r"C/C(=C\CCC1(C2CC3C1(C3C2)C)C)/CO",
        "formula": "C15H24O",
        "mw": 220.36,
        "tgsc_h": 400.0,
        "broad": ["Woody Base Note"],
        "is_carrier": False,
    },
    "Benzyl Salicylate": {
        "smiles": "C1=CC=C(C=C1)COC(=O)C2=CC=CC=C2O",
        "formula": "C14H12O3",
        "mw": 228.25,
        "tgsc_h": 400.0,
        "broad": ["Floral Heart Note", "Balsamic / Amber Note", "Musky / Animalic Note"],
        "is_carrier": False,
    },
    "Ambroxan": {
        "smiles": "C[C@]12CCCC([C@@H]1CC[C@@]3([C@@H]2CCO3)C)(C)C",
        "formula": "C16H28O",
        "mw": 236.40,
        "tgsc_h": 450.0,
        "broad": ["Woody Base Note", "Balsamic / Amber Note", "Musky / Animalic Note"],
        "is_carrier": False,
    },
    "Muscone": {
        "smiles": "CC1CCCCCCCCCCCCC(=O)C1",
        "formula": "C16H30O",
        "mw": 238.41,
        "tgsc_h": 450.0,
        "broad": ["Musky / Animalic Note"],
        "is_carrier": False,
    },
    "Galaxolide": {
        "smiles": "CC1COCC2=CC3=C(C=C12)C(C(C3(C)C)C)(C)C",
        "formula": "C18H26O",
        "mw": 258.40,
        "tgsc_h": 500.0,
        "broad": ["Musky / Animalic Note"],
        "is_carrier": False,
    },
    "Ethylene Brassylate": {
        "smiles": "C1CCCCCC(=O)OCCOC(=O)CCCCC1",
        "formula": "C15H26O4",
        "mw": 270.37,
        "tgsc_h": 500.0,
        "broad": ["Musky / Animalic Note"],
        "is_carrier": False,
    },
}


def validate_registry() -> None:
    """Checks every molecule SMILES, chemical formula, and MW with RDKit."""
    for name, info in MOLECULES.items():
        mol = Chem.MolFromSmiles(info["smiles"])
        if mol is None:
            raise ValueError(f"Invalid SMILES for {name}: {info['smiles']}")
        calc_formula = rdMolDescriptors.CalcMolFormula(mol)
        calc_mw = float(Descriptors.MolWt(mol))
        if calc_formula != info["formula"]:
            raise AssertionError(
                f"Formula mismatch for {name}: expected {info['formula']}, got {calc_formula}"
            )
        if abs(calc_mw - info["mw"]) >= 0.1:
            raise AssertionError(
                f"MW mismatch for {name}: expected {info['mw']}, got {calc_mw:.2f}"
            )


def make_formula(items: List[Tuple[str, float]]) -> List[Dict[str, Any]]:
    """Constructs formula component entries and validates 100% weight sum."""
    pct_sum = sum(pct for _, pct in items)
    if abs(pct_sum - 100.0) > 1e-6:
        raise ValueError(f"Formula percentages sum to {pct_sum}, expected 100.0: {items}")
    out: List[Dict[str, Any]] = []
    for name, pct in items:
        if name not in MOLECULES:
            raise KeyError(f"Unknown molecule: {name}")
        m = MOLECULES[name]
        out.append({
            "name": name,
            "smiles": m["smiles"],
            "quantity_pct": float(pct),
            "tgsc_h": m["tgsc_h"],
            "broad": list(m["broad"]),
            "is_carrier": m["is_carrier"],
        })
    return out


def build_benchmark() -> Dict[str, Any]:
    validate_registry()

    # Tier 1: 25 Diverse Pairs (20 high_contrast + 5 subtle_adjacent)
    # Every band is tightened (~1 decade max width) with explicit fixed wall-clock anchors [fixed_t_a, fixed_t_b]
    tier1_specs = [
        # (id, subtype, title, items, mol_a, mol_b, temp_c, sub, ref_band, fixed_a, fixed_b, rationale)
        ("t1_01", "high_contrast", "Ethyl Butyrate (50%) -> Coumarin (50%)", [("Ethyl Butyrate", 50), ("Coumarin", 50)], "Ethyl Butyrate", "Coumarin", 22.0, "blotter", [0.05, 0.8], 0.05, 5.0, "High-VP ester vs solid coumarin"),
        ("t1_02", "high_contrast", "Isoamyl Acetate (60%) -> Guaiacol (40%)", [("Isoamyl Acetate", 60), ("Guaiacol", 40)], "Isoamyl Acetate", "Guaiacol", 22.0, "blotter", [0.1, 1.5], 0.05, 5.0, "Top fruity ester vs phenolic smoke heart-base"),
        ("t1_03", "high_contrast", "alpha-Pinene (60%) -> Ethyl Maltol (40%)", [("alpha-Pinene", 60), ("Ethyl Maltol", 40)], "alpha-Pinene", "Ethyl Maltol", 22.0, "blotter", [0.15, 1.8], 0.05, 5.0, "Volatile monoterpene vs crystalline maltol base"),
        ("t1_04", "high_contrast", "Hexyl Acetate (55%) -> Indole (45%)", [("Hexyl Acetate", 55), ("Indole", 45)], "Hexyl Acetate", "Indole", 22.0, "blotter", [0.2, 2.5], 0.10, 7.0, "Top ester vs potent nitrogenous white-floral base"),
        ("t1_05", "high_contrast", "d-Limonene (60%) -> Vanillin (40%)", [("d-Limonene", 60), ("Vanillin", 40)], "d-Limonene", "Vanillin", 22.0, "blotter", [0.3, 3.0], 0.10, 7.0, "Classic citrus terpene vs vanillin base"),
        ("t1_06", "high_contrast", "Eucalyptol (55%) -> Patchoulol (45%)", [("Eucalyptol", 55), ("Patchoulol", 45)], "Eucalyptol", "Patchoulol", 22.0, "blotter", [0.3, 3.0], 0.10, 7.0, "Camphoraceous ether vs earthy sesquiterpene alcohol"),
        ("t1_07", "high_contrast", "cis-3-Hexenol (45%) -> Ethylene Brassylate (55%)", [("cis-3-Hexenol", 45), ("Ethylene Brassylate", 55)], "cis-3-Hexenol", "Ethylene Brassylate", 22.0, "blotter", [0.3, 3.5], 0.10, 10.0, "Green leaf alcohol vs macrocyclic musk"),
        ("t1_08", "high_contrast", "Octanal (40%) -> alpha-Santalol (60%)", [("Octanal", 40), ("alpha-Santalol", 60)], "Octanal", "alpha-Santalol", 22.0, "blotter", [0.5, 5.0], 0.10, 10.0, "Aldehydic citrus top vs sandalwood sesquiterpene alcohol"),
        ("t1_09", "high_contrast", "d-Limonene (50%) -> Galaxolide (50%)", [("d-Limonene", 50), ("Galaxolide", 50)], "d-Limonene", "Galaxolide", 22.0, "blotter", [0.3, 3.5], 0.10, 10.0, "Citrus monoterpene vs polycyclic musk"),
        ("t1_10", "high_contrast", "Mata/Teixeira Ethanol/Limonene/Geraniol Archetype", [("Ethanol", 80), ("d-Limonene", 10), ("Geraniol", 10)], "d-Limonene", "Geraniol", 22.0, "blotter", [0.05, 0.8], 0.03, 5.0, "Mata/Teixeira et al. ethanol + limonene + geraniol evaporation pair"),
        ("t1_11", "high_contrast", "Mata/Teixeira Ethanol/Linalool/Vanillin Heart->Base", [("Ethanol", 80), ("Linalool", 10), ("Vanillin", 10)], "Linalool", "Vanillin", 22.0, "blotter", [0.8, 10.0], 0.10, 14.0, "Ethanol-diluted floral heart vs vanillin base"),
        ("t1_12", "high_contrast", "Ethanol/Linalyl Acetate/Ambroxan on Skin (32C)", [("Ethanol", 75), ("Linalyl Acetate", 15), ("Ambroxan", 10)], "Linalyl Acetate", "Ambroxan", 32.0, "skin", [1.0, 10.0], 0.10, 14.0, "Skin evaporation transition from bergamot ester to Ambroxan"),
        ("t1_13", "high_contrast", "Ethyl Acetate (50%) -> Muscone (50%)", [("Ethyl Acetate", 50), ("Muscone", 50)], "Ethyl Acetate", "Muscone", 22.0, "blotter", [0.02, 0.4], 0.02, 3.5, "Ultra-volatile ester vs macrocyclic ketone musk"),
        ("t1_14", "high_contrast", "Hexanal (55%) -> gamma-Undecalactone (45%)", [("Hexanal", 55), ("gamma-Undecalactone", 45)], "Hexanal", "gamma-Undecalactone", 22.0, "blotter", [0.05, 0.8], 0.03, 5.0, "C6 green aldehyde vs peach lactone base"),
        ("t1_15", "high_contrast", "Myrcene (50%) -> Cinnamaldehyde (50%)", [("Myrcene", 50), ("Cinnamaldehyde", 50)], "Myrcene", "Cinnamaldehyde", 22.0, "blotter", [0.2, 2.5], 0.05, 7.0, "Monoterpene top vs spicy aromatic aldehyde"),
        ("t1_16", "high_contrast", "Benzaldehyde (55%) -> Piperonal (45%)", [("Benzaldehyde", 55), ("Piperonal", 45)], "Benzaldehyde", "Piperonal", 22.0, "blotter", [0.2, 2.5], 0.05, 7.0, "Almond top aldehyde vs heliotropin benzodioxole base"),
        ("t1_17", "high_contrast", "Nonanal (50%) -> Cashmeran (50%)", [("Nonanal", 50), ("Cashmeran", 50)], "Nonanal", "Cashmeran", 22.0, "blotter", [0.5, 6.0], 0.10, 14.0, "C9 waxy aldehyde vs woody musky cashmeran"),
        ("t1_18", "high_contrast", "L-Menthol (50%) -> Cedrol (50%)", [("L-Menthol", 50), ("Cedrol", 50)], "L-Menthol", "Cedrol", 22.0, "blotter", [0.5, 8.0], 0.10, 14.0, "Cool monoterpene alcohol vs dry cedar sesquiterpene alcohol"),
        ("t1_19", "high_contrast", "Decanal (50%) -> Muscone (50%)", [("Decanal", 50), ("Muscone", 50)], "Decanal", "Muscone", 22.0, "blotter", [1.0, 12.0], 0.10, 20.0, "C10 citrus aldehyde vs macrocyclic ketone musk"),
        ("t1_20", "high_contrast", "Benzyl Acetate (55%) -> Benzyl Salicylate (45%)", [("Benzyl Acetate", 55), ("Benzyl Salicylate", 45)], "Benzyl Acetate", "Benzyl Salicylate", 22.0, "blotter", [1.0, 15.0], 0.10, 20.0, "Jasmine floral ester vs heavy salicylate fixative"),
        # Subtle / adjacent heart-to-base or heart-to-heart crossovers in ethanol
        ("t1_21", "subtle_adjacent", "Ethanol/Linalool/Geraniol Subtle Floral Shift", [("Ethanol", 70), ("Linalool", 15), ("Geraniol", 15)], "Linalool", "Geraniol", 22.0, "blotter", [0.8, 12.0], 0.10, 14.0, "Closely adjacent monoterpene alcohols"),
        ("t1_22", "subtle_adjacent", "Ethanol/Citral/Eugenol Citrus->Spicy Shift", [("Ethanol", 70), ("Citral", 15), ("Eugenol", 15)], "Citral", "Eugenol", 22.0, "blotter", [1.0, 15.0], 0.10, 20.0, "Mid-heart aldehyde vs phenolic spice"),
        ("t1_23", "subtle_adjacent", "Ethanol/2-Phenylethanol/Beta-Ionone Rose->Violet", [("Ethanol", 70), ("2-Phenylethanol", 15), ("Beta-Ionone", 15)], "2-Phenylethanol", "Beta-Ionone", 22.0, "blotter", [1.0, 18.0], 0.10, 20.0, "Aromatic rose alcohol vs woody violet ketone"),
        ("t1_24", "subtle_adjacent", "Ethanol/Linalool/gamma-Undecalactone Floral->Peach", [("Ethanol", 70), ("Linalool", 15), ("gamma-Undecalactone", 15)], "Linalool", "gamma-Undecalactone", 22.0, "blotter", [0.8, 12.0], 0.10, 14.0, "Floral alcohol vs C11 fruity lactone"),
        ("t1_25", "subtle_adjacent", "Ethanol/Beta-Caryophyllene/Cashmeran Woody Drydown", [("Ethanol", 70), ("Beta-Caryophyllene", 15), ("Cashmeran", 15)], "Beta-Caryophyllene", "Cashmeran", 22.0, "blotter", [2.0, 28.0], 0.25, 28.0, "Drydown shift from sesquiterpene spice to cashmeran musk"),
    ]

    tier1_cases = []
    for cid, subtype, title, items, mol_a, mol_b, tc, sub, ref_band, fa, fb, rationale in tier1_specs:
        tier1_cases.append({
            "id": cid,
            "subtype": subtype,
            "title": title,
            "formula": make_formula(items),
            "mol_a": mol_a,
            "mol_b": mol_b,
            "tgsc_a_h": MOLECULES[mol_a]["tgsc_h"],
            "tgsc_b_h": MOLECULES[mol_b]["tgsc_h"],
            "broad_a": list(MOLECULES[mol_a]["broad"]),
            "broad_b": list(MOLECULES[mol_b]["broad"]),
            "temp_celsius": tc,
            "substrate": sub,
            "ref_band_hours": ref_band,
            "fixed_t_a": fa,
            "fixed_t_b": fb,
            "rationale": rationale,
        })

    # Tier 2: 8 Multi-Component Pyramids (with fixed wall-clock anchors [top, heart, base])
    tier2_specs = [
        ("t2_01", "Modern Woody Amber EDP (Blotter 22C)", [("Ethanol", 80), ("d-Limonene", 8), ("Linalool", 6), ("Ambroxan", 6)], ["d-Limonene", "Linalool", "Ambroxan"], 22.0, "blotter", [0.05, 1.0, 14.0]),
        ("t2_02", "Citrus Floral Vanilla EDP (Skin 32C)", [("Ethanol", 80), ("d-Limonene", 8), ("Linalool", 6), ("Vanillin", 6)], ["d-Limonene", "Linalool", "Vanillin"], 32.0, "skin", [0.03, 0.70, 10.0]),
        ("t2_03", "Mata/Teixeira Ethanol/Limonene/Linalool/Geraniol", [("Ethanol", 80), ("d-Limonene", 8), ("Linalool", 7), ("Geraniol", 5)], ["d-Limonene", "Linalool", "Geraniol"], 22.0, "blotter", [0.05, 0.70, 10.0]),
        ("t2_04", "Green Jasmine Musk in DPG (Blotter 22C)", [("Dipropylene Glycol", 70), ("cis-3-Hexenol", 10), ("Benzyl Acetate", 12), ("Ethylene Brassylate", 8)], ["cis-3-Hexenol", "Benzyl Acetate", "Ethylene Brassylate"], 22.0, "blotter", [0.10, 5.0, 28.0]),
        ("t2_05", "Fresh Fougere Pyramid in EtOH (Blotter 22C)", [("Ethanol", 75), ("alpha-Pinene", 8), ("Linalool", 9), ("Coumarin", 8)], ["alpha-Pinene", "Linalool", "Coumarin"], 22.0, "blotter", [0.05, 1.0, 14.0]),
        ("t2_06", "Fruity Rose Cedar in TEC (Blotter 22C)", [("Triethyl Citrate", 70), ("Ethyl Butyrate", 10), ("Geraniol", 12), ("Cedrol", 8)], ["Ethyl Butyrate", "Geraniol", "Cedrol"], 22.0, "blotter", [0.05, 2.5, 28.0]),
        ("t2_07", "Aldehydic Spicy Vanilla in IPM (Skin 32C)", [("Isopropyl Myristate", 75), ("Octanal", 8), ("Eugenol", 10), ("Vanillin", 7)], ["Octanal", "Eugenol", "Vanillin"], 32.0, "skin", [0.05, 3.5, 28.0]),
        ("t2_08", "Herbal Rose Sandalwood in EtOH (Skin 32C)", [("Ethanol", 75), ("Eucalyptol", 9), ("2-Phenylethanol", 9), ("alpha-Santalol", 7)], ["Eucalyptol", "2-Phenylethanol", "alpha-Santalol"], 32.0, "skin", [0.03, 1.0, 14.0]),
    ]

    tier2_cases = []
    for cid, title, items, seq, tc, sub, fanc in tier2_specs:
        tier2_cases.append({
            "id": cid,
            "title": title,
            "formula": make_formula(items),
            "sequence": seq,
            "expected_broad_sequence": [list(MOLECULES[m]["broad"]) for m in seq],
            "temp_celsius": tc,
            "substrate": sub,
            "fixed_anchors": fanc,
        })

    # Tier 3: 15 Objective Comparative Physics Law Groups (41 runs, ZERO guessed windows)
    tier3_groups: List[Dict[str, Any]] = []

    # 3A. Fixed-Base Ethanol Ratio Law: Base B fixed at 5%, top note A varies [2%, 8%, 20%] in Ethanol -> t50 strictly increases
    ratio_pairs = [
        ("t3_ratio_01", "Fixed-Base Ratio Law: d-Limonene [2/8/20%] + 5% Vanillin in EtOH", "d-Limonene", "Vanillin"),
        ("t3_ratio_02", "Fixed-Base Ratio Law: Ethyl Butyrate [2/8/20%] + 5% Coumarin in EtOH", "Ethyl Butyrate", "Coumarin"),
        ("t3_ratio_03", "Fixed-Base Ratio Law: cis-3-Hexenol [2/8/20%] + 5% Ethylene Brassylate in EtOH", "cis-3-Hexenol", "Ethylene Brassylate"),
        ("t3_ratio_04", "Fixed-Base Ratio Law: Eucalyptol [2/8/20%] + 5% Cedrol in EtOH", "Eucalyptol", "Cedrol"),
    ]
    for gid, title, ma, mb in ratio_pairs:
        runs = []
        for pa in (2, 8, 20):
            pb = 5
            pe = 100 - pa - pb
            runs.append({
                "label": f"{pa}%A",
                "formula": make_formula([("Ethanol", pe), (ma, pa), (mb, pb)]),
                "temp_celsius": 22.0,
                "substrate": "blotter",
            })
        tier3_groups.append({
            "id": gid,
            "title": title,
            "law_type": "ratio_monotonic",
            "expected_relation": "strict_increasing",
            "mol_a": ma,
            "mol_b": mb,
            "runs": runs,
        })

    # 3B. Temperature-Shift Law: 15C > 22C > 32C
    temp_pairs = [
        ("t3_temp_01", "Temp Law: d-Limonene (50%) -> Vanillin (50%)", [("d-Limonene", 50), ("Vanillin", 50)], "d-Limonene", "Vanillin"),
        ("t3_temp_02", "Temp Law: Eucalyptol (50%) -> Patchoulol (50%)", [("Eucalyptol", 50), ("Patchoulol", 50)], "Eucalyptol", "Patchoulol"),
        ("t3_temp_03", "Temp Law: alpha-Pinene (50%) -> Ethyl Maltol (50%)", [("alpha-Pinene", 50), ("Ethyl Maltol", 50)], "alpha-Pinene", "Ethyl Maltol"),
        ("t3_temp_04", "Temp Law: EtOH/Limonene/Ambroxan", [("Ethanol", 80), ("d-Limonene", 10), ("Ambroxan", 10)], "d-Limonene", "Ambroxan"),
    ]
    for gid, title, items, ma, mb in temp_pairs:
        runs = [
            {
                "label": f"{int(tc)}C",
                "formula": make_formula(items),
                "temp_celsius": tc,
                "substrate": "blotter",
            }
            for tc in (15.0, 22.0, 32.0)
        ]
        tier3_groups.append({
            "id": gid,
            "title": title,
            "law_type": "temp_monotonic",
            "expected_relation": "strict_decreasing",
            "mol_a": ma,
            "mol_b": mb,
            "runs": runs,
        })

    # 3C. Solvent Matrix Law: 80% Ethanol < 70% Heavy Carrier
    solv_pairs = [
        ("t3_solv_01", "Solvent Law: d-Limonene/Vanillin (EtOH vs TEC)", "d-Limonene", "Vanillin", "Triethyl Citrate"),
        ("t3_solv_02", "Solvent Law: cis-3-Hexenol/Ethylene Brassylate (EtOH vs DPG)", "cis-3-Hexenol", "Ethylene Brassylate", "Dipropylene Glycol"),
        ("t3_solv_03", "Solvent Law: Ethyl Butyrate/Coumarin (EtOH vs IPM)", "Ethyl Butyrate", "Coumarin", "Isopropyl Myristate"),
        ("t3_solv_04", "Solvent Law: alpha-Pinene/Cedrol (EtOH vs DPG)", "alpha-Pinene", "Cedrol", "Dipropylene Glycol"),
    ]
    for gid, title, ma, mb, heavy in solv_pairs:
        tier3_groups.append({
            "id": gid,
            "title": title,
            "law_type": "solvent_matrix",
            "expected_relation": "strict_increasing",
            "mol_a": ma,
            "mol_b": mb,
            "runs": [
                {
                    "label": "80% Ethanol",
                    "formula": make_formula([("Ethanol", 80), (ma, 10), (mb, 10)]),
                    "temp_celsius": 22.0,
                    "substrate": "blotter",
                },
                {
                    "label": f"70% {heavy}",
                    "formula": make_formula([(heavy, 70), (ma, 15), (mb, 15)]),
                    "temp_celsius": 22.0,
                    "substrate": "blotter",
                },
            ],
        })

    # 3D. Fixative Trapping Law: hold A=10%, B=10% constant, increase heavy carrier [0, 30, 60]% balanced by EtOH -> delays t50
    fix_specs = [
        ("t3_fix_01", "Fixative Trapping: d-Limonene(10)/Vanillin(10) in TEC [0/30/60%]", "d-Limonene", "Vanillin", "Triethyl Citrate"),
        ("t3_fix_02", "Fixative Trapping: cis-3-Hexenol(10)/Ethylene Brassylate(10) in DPG [0/30/60%]", "cis-3-Hexenol", "Ethylene Brassylate", "Dipropylene Glycol"),
        ("t3_fix_03", "Fixative Trapping: Ethyl Butyrate(10)/Coumarin(10) in IPM [0/30/60%]", "Ethyl Butyrate", "Coumarin", "Isopropyl Myristate"),
    ]
    for gid, title, ma, mb, carrier in fix_specs:
        runs = []
        for pc in (0, 30, 60):
            pe = 80 - pc
            items = [(ma, 10), (mb, 10)]
            if pe > 0:
                items.insert(0, ("Ethanol", pe))
            if pc > 0:
                items.insert(0, (carrier, pc))
            runs.append({
                "label": f"{pc}%{''.join(w[0] for w in carrier.split())}",
                "formula": make_formula(items),
                "temp_celsius": 22.0,
                "substrate": "blotter",
            })
        tier3_groups.append({
            "id": gid,
            "title": title,
            "law_type": "fixative_trapping",
            "expected_relation": "strict_increasing",
            "mol_a": ma,
            "mol_b": mb,
            "runs": runs,
        })

    # Tier 4: 6 Valid Negative Controls
    tier4_specs = [
        ("t4_01", "Co-Dominant Rose Alcohols (Geraniol + Citronellol)", [("Geraniol", 50), ("Citronellol", 50)], "co_dominant", "Geraniol", "Citronellol", 12.0),
        ("t4_02", "Co-Dominant Monoterpenes within 1h Lifespan", [("d-Limonene", 50), ("gamma-Terpinene", 50)], "co_dominant", "d-Limonene", "gamma-Terpinene", 1.0),
        ("t4_03", "Co-Dominant Vanilla Phenols (Vanillin + Ethyl Vanillin)", [("Vanillin", 55), ("Ethyl Vanillin", 45)], "co_dominant", "Vanillin", "Ethyl Vanillin", 24.0),
        ("t4_04", "Single-Dominant Base Ambergris (Ambroxan 98% / EB 2%)", [("Ambroxan", 98), ("Ethylene Brassylate", 2)], "single_dominant", "Ambroxan", "Ethylene Brassylate", 24.0),
        ("t4_05", "Single-Dominant Coumarin Base (Coumarin 95% / Vanillin 5%)", [("Coumarin", 95), ("Vanillin", 5)], "single_dominant", "Coumarin", "Vanillin", 24.0),
        ("t4_06", "DPG-Diluted Co-Dominant Vanillin + Ethyl Vanillin", [("Dipropylene Glycol", 70), ("Vanillin", 15), ("Ethyl Vanillin", 15)], "co_dominant", "Vanillin", "Ethyl Vanillin", 24.0),
    ]
    tier4_cases = []
    for cid, title, items, ctype, ma, mb, max_h in tier4_specs:
        tier4_cases.append({
            "id": cid,
            "title": title,
            "control_type": ctype,
            "formula": make_formula(items),
            "mol_a": ma,
            "mol_b": mb,
            "max_eval_hours": max_h,
            "temp_celsius": 22.0,
            "substrate": "blotter",
        })

    return {
        "metadata": {
            "version": "2.1",
            "description": "Upgraded 4-tier Crossover Phase Benchmark (25 Tier-1 pairs, fixed-base ratio & fixative-trapping laws, dual Self-Phase & Fixed-Clock semantics, Physics-vs-Perception gap diagnostics).",
            "molecule_count": len(MOLECULES),
            "counts": {
                "tier1_pairs": len(tier1_cases),
                "tier1_high_contrast": sum(1 for c in tier1_cases if c["subtype"] == "high_contrast"),
                "tier1_subtle_adjacent": sum(1 for c in tier1_cases if c["subtype"] == "subtle_adjacent"),
                "tier2_pyramids": len(tier2_cases),
                "tier3_comparative_laws": len(tier3_groups),
                "tier3_total_runs": sum(len(g["runs"]) for g in tier3_groups),
                "tier4_negative_controls": len(tier4_cases),
            },
        },
        "tier1_pairs": tier1_cases,
        "tier2_pyramids": tier2_cases,
        "tier3_comparative_laws": tier3_groups,
        "tier4_negative_controls": tier4_cases,
    }


def main() -> None:
    data = build_benchmark()
    OUT_PATH.write_text(json.dumps(data, indent=2))
    print(f"Validated {len(MOLECULES)} molecules and wrote {OUT_PATH}")
    print("Counts:", data["metadata"]["counts"])


if __name__ == "__main__":
    main()
