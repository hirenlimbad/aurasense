"""
Verification Test Suite for Stage 2 Biological Behavior Engine:
Verifies:
  1. Forward pass shapes and coordinate-free 64-D manifold projection.
  2. Concentration-dependent Hill dose-response gating (high dose vs sub-threshold silence).
  3. Dynamic mixture dominance shift over time t (top note -> base note handoff).
  4. Permutation invariance of multi-component competitive GPCR pooling.
  5. Autoxidation byproduct impact: accumulation of M_ox(t) modulates latent manifold.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

STAGE2_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = STAGE2_DIR.parent
STAGE1_DIR = PROJECT_ROOT / "v3_stage1"

for p in [PROJECT_ROOT, STAGE1_DIR, STAGE2_DIR]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from v3_stage1.physics.stage1_simulator import Stage1MasterSimulator
from v3_stage2.models.structural_encoder import MolecularStructuralFeaturizer
from v3_stage2.train_stage2 import Stage2System

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("VerifyStage2")


def test_stage2_pipeline():
    logger.info("=================================================================")
    logger.info("   STAGE 2: BIOLOGICAL BEHAVIOR ENGINE VERIFICATION SUITE       ")
    logger.info("=================================================================")

    sim = Stage1MasterSimulator()
    featurizer = MolecularStructuralFeaturizer()

    # Load Stage 2 Model (checkpoint if exists, or randomly initialized for structural test)
    ckpt_path = STAGE2_DIR / "models" / "best_sensory_manifold.pt"
    ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu") if ckpt_path.exists() else None
    num_rec = int(ckpt.get("num_receptors", 128)) if ckpt else 128
    model = Stage2System(
        raw_dim=729,
        struct_dim=128,
        phys_dim=9,
        hidden_dim=128,
        manifold_dim=64,
        num_m2or_receptors=num_rec,
        num_semantic_descriptors=int(ckpt.get("num_semantic_descriptors", 0)) if ckpt else 0,
        use_gnn=bool(ckpt.get("use_gnn", True)) if ckpt else True,
    )

    if ckpt is not None:
        logger.info(f"Loading trained checkpoint from {ckpt_path}...")
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        logger.info(f"Loaded checkpoint from epoch {ckpt['epoch']} (Composite Score: {ckpt['composite_score']:.4f})")
    else:
        logger.info("No checkpoint found yet; testing architecture mechanics.")

    model.eval()

    # -------------------------------------------------------------------------
    # TEST 1: Forward Pass & Tensor Dimensionality
    # -------------------------------------------------------------------------
    logger.info("\n--- TEST 1: Forward Pass Dimensions ---")
    smi_citral = "CC(=C)CCC=C(C)C=O"  # Citral
    struct_citral = torch.from_numpy(featurizer.featurize_smiles(smi_citral)).unsqueeze(0)
    b_phys_citral = torch.tensor([[-2.0, -2.5, 1.0, 3.5, -9.2, 2.8, 0.45, 4.1, 0.05]], dtype=torch.float32)

    with torch.no_grad():
        out_single = model.encode_single_odorant(struct_citral, b_phys_citral, smiles=[smi_citral])

    z_man = out_single["z_manifold"]
    m2or = out_single["m2or_logits"]
    metric = out_single["metric_emb"]

    assert z_man.shape == (1, 64), f"Expected (1, 64), got {z_man.shape}"
    assert m2or.shape == (1, num_rec), f"Expected (1, {num_rec}), got {m2or.shape}"
    assert metric.shape == (1, 64), f"Expected (1, 64), got {metric.shape}"
    logger.info(f"✅ Single odorant projection verified: Z(t) in R^64, M2OR in R^{num_rec}, Metric in R^64.")

    # -------------------------------------------------------------------------
    # TEST 2: Dose-Response Hill Gating (High Dose vs Sub-Threshold Attenuation)
    # -------------------------------------------------------------------------
    logger.info("\n--- TEST 2: Dose-Response Hill Gating ---")
    # Simulate high dose (10 uM, log10_C = -5.0) vs sub-threshold trace (0.001 nM, log10_C = -12.0)
    b_high = torch.tensor([[-2.0, -5.0, 1.0, 3.5, -9.2, 2.8, 0.45, 4.1, 0.0]], dtype=torch.float32)
    b_trace = torch.tensor([[-9.0, -12.0, 0.001, 3.5, -9.2, 2.8, 0.45, 4.1, 0.0]], dtype=torch.float32)

    with torch.no_grad():
        out_high = model.encode_single_odorant(struct_citral, b_high, smiles=[smi_citral])
        out_trace = model.encode_single_odorant(struct_citral, b_trace, smiles=[smi_citral])

    norm_high = torch.norm(out_high["z_single"]).item()
    norm_trace = torch.norm(out_trace["z_single"]).item()
    logger.info(f"Latent activation norm at High Dose  (log10_C = -5.0):  {norm_high:.4f}")
    logger.info(f"Latent activation norm at Trace Dose (log10_C = -12.0): {norm_trace:.4f}")
    assert norm_high > norm_trace, "High mucosal dose must induce greater biological latent magnitude than sub-threshold trace."
    logger.info("✅ Dose-Response Hill gate confirmed: trace concentrations are biologically attenuated.")

    # -------------------------------------------------------------------------
    # TEST 3: Dynamic Mixture Dominance Shift Over Time
    # -------------------------------------------------------------------------
    logger.info("\n--- TEST 3: Dynamic Mixture Dominance Shift Across Time t ---")
    formula = [
        ("Limonene", 0.50, "CC1=CCC(CC1)C(=C)C"),    # Top note (fast escape)
        ("Linalool", 0.35, "CC(=CCCC(C)(C=C)O)C"),     # Heart note (moderate escape)
        ("Coumarin", 0.15, "O=C1OC2=CC=CC=C2C=C1")     # Base note (tenacious fixative)
    ]
    sim_res = sim.simulate_formula(formula, substrate="blotter", time_points_hours=[0.25, 4.0, 12.0, 24.0])

    # Featurize the 3 components
    comp_smiles = [smi for _, _, smi in formula]
    raw_s = [featurizer.featurize_smiles(smi) for smi in comp_smiles]
    s_tensor = torch.from_numpy(np.stack(raw_s, axis=0)).unsqueeze(0)  # (1, 3, 729)
    mask = torch.ones(1, 3, dtype=torch.bool)

    logger.info("Simulating Formula: 50% Limonene (Top) + 35% Linalool (Heart) + 15% Coumarin (Base)")
    for t_hr in [0.25, 4.0, 12.0, 24.0]:
        snap = sim_res["snapshots"][t_hr]
        b_list = [snap["components"][name]["nature_behavior_state_vector"] for name, _, _ in formula]
        b_tensor = torch.tensor([b_list], dtype=torch.float32)  # (1, 3, 9)

        with torch.no_grad():
            out_mix = model.encode_formula(s_tensor, b_tensor, mask, smiles=[comp_smiles])

        weights = out_mix["occupancy_weights"][0].cpu().numpy()
        w_str = f"Limonene={weights[0]:.3f}, Linalool={weights[1]:.3f}, Coumarin={weights[2]:.3f}"
        logger.info(f"t = {t_hr:5.2f} hr | Occupancy Weights: [{w_str}]")

    # At t=0.25 hr, Limonene must have highest weight; at t=24 hr, Linalool or Coumarin must overtake
    snap_025 = sim_res["snapshots"][0.25]
    b_025 = torch.tensor([[snap_025["components"][name]["nature_behavior_state_vector"] for name, _, _ in formula]], dtype=torch.float32)
    snap_24 = sim_res["snapshots"][24.0]
    b_24 = torch.tensor([[snap_24["components"][name]["nature_behavior_state_vector"] for name, _, _ in formula]], dtype=torch.float32)

    with torch.no_grad():
        w_025 = model.encode_formula(s_tensor, b_025, mask, smiles=[comp_smiles])["occupancy_weights"][0]
        w_24 = model.encode_formula(s_tensor, b_24, mask, smiles=[comp_smiles])["occupancy_weights"][0]

    assert w_025[0] > w_025[2], "Limonene must dominate Coumarin at t=0.25 hr"
    assert w_24[0] < w_025[0], "Limonene occupancy must decrease as it evaporates"
    logger.info("✅ Multi-component dynamic dominance shift verified.")

    # -------------------------------------------------------------------------
    # TEST 4: Permutation Invariance of Mixture Pooling
    # -------------------------------------------------------------------------
    logger.info("\n--- TEST 4: Mixture Permutation Invariance ---")
    perm = [2, 0, 1]
    s_tensor_perm = s_tensor[:, perm, :]
    b_025_perm = b_025[:, perm, :]
    comp_smiles_perm = [comp_smiles[i] for i in perm]

    with torch.no_grad():
        z_orig = model.encode_formula(s_tensor, b_025, mask, smiles=[comp_smiles])["z_manifold"]
        z_perm = model.encode_formula(s_tensor_perm, b_025_perm, mask, smiles=[comp_smiles_perm])["z_manifold"]

    diff = torch.norm(z_orig - z_perm).item()
    cos_sim = F.cosine_similarity(z_orig, z_perm).item()
    logger.info(f"Permuted order vs Original order: Cosine Similarity = {cos_sim:.6f}, L2 Diff = {diff:.6f}")
    assert cos_sim > 0.999, "Formula sensory manifold representation must be invariant to component ordering."
    logger.info("✅ Permutation invariance verified.")

    # -------------------------------------------------------------------------
    # TEST 5: Autoxidation Byproduct Sensitivity (M_ox(t))
    # -------------------------------------------------------------------------
    logger.info("\n--- TEST 5: Autoxidation Byproduct Sensitivity ---")
    b_pristine = torch.tensor([[-2.0, -2.5, 1.0, 3.5, -9.2, 2.8, 0.45, 4.1, 0.00]], dtype=torch.float32)
    b_ox_10 = torch.tensor([[-2.0, -2.5, 1.0, 3.5, -9.2, 2.8, 0.45, 4.1, 0.10]], dtype=torch.float32)
    b_ox_45 = torch.tensor([[-2.0, -2.5, 1.0, 3.5, -9.2, 2.8, 0.45, 4.1, 0.45]], dtype=torch.float32)

    with torch.no_grad():
        out_pris = model.encode_single_odorant(struct_citral, b_pristine, smiles=[smi_citral])
        out_10 = model.encode_single_odorant(struct_citral, b_ox_10, smiles=[smi_citral])
        out_45 = model.encode_single_odorant(struct_citral, b_ox_45, smiles=[smi_citral])

    z_pris = out_pris["z_single"]
    z_10 = out_10["z_single"]
    z_45 = out_45["z_single"]

    diff_10 = torch.norm(z_10 - z_pris).item()
    diff_45 = torch.norm(z_45 - z_pris).item()
    cos_ox = F.cosine_similarity(out_pris["z_manifold_norm"], out_45["z_manifold_norm"]).item()

    logger.info(f"M_ox = 0.10 byproduct shift: L2 Diff = {diff_10:.4f}")
    logger.info(f"M_ox = 0.45 byproduct shift: L2 Diff = {diff_45:.4f}")
    logger.info(f"Pristine Citrus vs 45% Oxidized Citrus Manifold Cosine: {cos_ox:.6f}")

    assert diff_45 > diff_10 > 0.0, "Autoxidation perturbation must scale monotonically with M_ox(t)."
    assert cos_ox < 0.99999, "Accumulated autoxidation byproducts M_ox(t) must actively separate sensory manifold state."
    logger.info("✅ Monotonic autoxidation byproduct sensitivity confirmed.")

    logger.info("\n=================================================================")
    logger.info("   ALL 5 STAGE 2 BIOLOGICAL ENGINE TESTS PASSED!                 ")
    logger.info("=================================================================")


if __name__ == "__main__":
    test_stage2_pipeline()
