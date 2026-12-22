#!/usr/bin/env python3
"""
Comprehensive Recipe and Observer Audit Suite
Executes multi-recipe simulations across all real DREAM observers, consensus panels,
and reference vocabularies across 24h evaporation timelines.

Outputs quantitative metrics, prediction sets, and biophysical shift telemetry
for an honest, rigorous scientific evaluation.
"""

import sys
import logging
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import torch

STAGE3_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = STAGE3_DIR.parent
STAGE1_DIR = PROJECT_ROOT / "v3_stage1"
STAGE2_DIR = PROJECT_ROOT / "v3_stage2"

for p in [PROJECT_ROOT, STAGE1_DIR, STAGE2_DIR, STAGE3_DIR]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from v3_stage3.models.user_semantic_engine import UserSemanticEngine

logging.basicConfig(level=logging.WARNING) # Keep logs concise for structured audit
logger = logging.getLogger("AuditSuite")

RECIPES = {
    "Recipe 1: Classic Chypre / Fougère": [
        ("Limonene", 0.50, "CC1=CCC(CC1)C(=C)C"),
        ("Linalool", 0.35, "CC(=CCCC(C)(C=C)O)C"),
        ("Coumarin", 0.15, "O=C1OC2=CC=CC=C2C=C1")
    ],
    "Recipe 2: Eau de Cologne (High Volatility Top)": [
        ("Limonene", 0.55, "CC1=CCC(CC1)C(=C)C"),
        ("Citral", 0.30, "CC(=C)CCC=C(C)C=O"),
        ("Linalool", 0.15, "CC(=CCCC(C)(C=C)O)C")
    ],
    "Recipe 3: Warm Amber Gourmand (Heavy Base)": [
        ("Linalool", 0.15, "CC(=CCCC(C)(C=C)O)C"),
        ("Coumarin", 0.50, "O=C1OC2=CC=CC=C2C=C1"),
        ("Vanillin", 0.35, "O=Cc1ccc(O)c(OC)c1")
    ],
    "Recipe 4: Grojsman Diffusive Accord (Woody-Floral)": [
        ("Iso E Super", 0.45, "CC(=O)C1(C)CC(C)C2=C(CCC(C)(C)C2)C1"),
        ("Hedione", 0.30, "COC(=O)CC1C(=O)CCCC1CCC"),
        ("Geraniol", 0.25, "CC(=CCCC(=CCO)C)C")
    ],
    "Recipe 5: Sweat Malodor Masking Accord": [
        ("Isovaleric Acid", 0.20, "CC(C)CC(=O)O"),
        ("Linalool", 0.50, "CC(=CCCC(C)(C=C)O)C"),
        ("Coumarin", 0.30, "O=C1OC2=CC=CC=C2C=C1")
    ]
}

TIME_POINTS = [0.25, 4.0, 24.0]


def run_comprehensive_audit():
    print("=========================================================================================")
    print("      DECOUPLED OLFACTORY INTELLIGENCE PLATFORM: EMPIRICAL PERFORMANCE AUDIT            ")
    print("=========================================================================================\n")

    engine = UserSemanticEngine(device="cpu")
    real_obs_ids = engine.load_real_observers()

    # Pre-register reference observers
    user_a = engine.get_or_create_user("western_perfumer", name="Western Analytical Perfumer")
    engine.register_user_tag(
        user_id="western_perfumer", tag_name="Citrus Top Note",
        exemplars=[("CC1=CCC(CC1)C(=C)C", -2.5, 0.0), ("CC(=C)CCC=C(C)C=O", -2.5, 0.0)],
        blend_tolerance=0.2000
    )
    engine.register_user_tag(
        user_id="western_perfumer", tag_name="Floral Heart Note",
        exemplars=[("CC(=CCCC(C)(C=C)O)C", -4.0, 0.0), ("CC(=CCCC(=CCO)C)C", -4.0, 0.0)],
        blend_tolerance=0.2457
    )
    engine.register_user_tag(
        user_id="western_perfumer", tag_name="Tonka Base Note",
        exemplars=[("O=C1OC2=CC=CC=C2C=C1", -5.5, 0.0), ("O=Cc1ccc(O)c(OC)c1", -5.5, 0.0)],
        blend_tolerance=0.2200
    )
    engine.register_user_tag(
        user_id="western_perfumer", tag_name="Oxidized Byproduct",
        exemplars=[("CC1=CCC(CC1)C(=C)C", -3.0, 0.45)],
        blend_tolerance=0.1290
    )

    featured_observers = [
        "dream_consensus_panel",
        "dream_subject_01",
        "dream_subject_12",
        "dream_subject_29",
        "dream_subject_37",
        "western_perfumer"
    ]

    all_results = {}

    for r_name, formula in RECIPES.items():
        print(f"\n#########################################################################################")
        print(f"  {r_name.upper()}")
        print(f"#########################################################################################")

        traj = engine.encode_formula_trajectory(formula, TIME_POINTS, substrate="blotter")

        # 1. Print Physical Evaporation & Headspace Shift
        print("\n--- Physical Stage 1 & 2 Dynamics Across Time ---")
        for t_hr in TIME_POINTS:
            snap = traj[t_hr]
            occ = snap["occupancy_weights"]
            occ_str = ", ".join([f"{k}: {v*100:.1f}%" for k, v in occ.items()])
            autox_max = max(snap["autoxidation_levels"].values()) * 100
            print(f"  [t = {t_hr:5.2f}h] Headspace Occupancy: [{occ_str}] | Autox: {autox_max:.2f}%")

        # 2. Evaluate across Observers
        print("\n--- Human Perceptual Evaluations (Stage 3 Conformal Sets) ---")
        for obs_id in featured_observers:
            user = engine.users.get(obs_id)
            if not user:
                continue

            print(f"\n  ► Observer: {user.name}")
            if getattr(user, "specific_anosmias", None):
                anosmic_names = [a["molecule_name"] for a in user.specific_anosmias[:2]]
                print(f"    [Genetic Anosmias in Trial: {', '.join(anosmic_names)}]")

            for t_hr in TIME_POINTS:
                z_t = traj[t_hr]["z_manifold_norm"]
                preds = user.predict_tags(z_t, alpha=0.10)
                active_tags = preds["active_tags"]
                all_tags = preds["all_evaluated_tags"]

                active_names = [f"'{t['tag_name']}' (cos={t['similarity']:.3f}, p={t['conformal_p_value']:.2f})" for t in active_tags]
                if not active_names:
                    active_str = "None (Prediction Set Empty - Unrecognized Novel Odor)"
                else:
                    active_str = ", ".join(active_names)

                # Show top ranked overall
                top_tag = all_tags[0]["tag_name"] if all_tags else "N/A"
                top_sim = all_tags[0]["similarity"] if all_tags else 0.0

                print(f"    t = {t_hr:5.2f}h | Active (90% Conf): [{active_str}]")
                print(f"             | Top Tag: '{top_tag}' (cos={top_sim:.4f}, q_hat={all_tags[0]['conformal_threshold']:.4f})")

    print("\n=========================================================================================")
    print("                              AUDIT COMPLETE                                             ")
    print("=========================================================================================\n")


if __name__ == "__main__":
    run_comprehensive_audit()
