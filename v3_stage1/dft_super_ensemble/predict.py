#!/usr/bin/env python3
# ==============================================================================
# 🚀 LEVEL 2 DFT GAP PREDICTOR (RELEASE 2.0 CLI & RUNNER)
# ==============================================================================
# Usage:
#   1. Single SMILES:
#        python predict.py --smiles "CC(=O)Oc1ccccc1C(=O)O"
#   2. Batch SMILES CSV:
#        python predict.py --input molecules.csv --output predictions.csv
#   3. Python Import:
#        from predict import predict_gap
#        result = predict_gap("CC(=O)Oc1ccccc1C(=O)O")
# ==============================================================================

import os
import sys
import argparse
from typing import Dict, List, Optional, Union

# Ensure the local release directory is on sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from dft_super_ensemble_engine import Level2SuperEnsemblePredictor

# Global cached predictor instance for ultra-fast repeated inference
_PREDICTOR_CACHE: Optional[Level2SuperEnsemblePredictor] = None


def get_predictor(device: Optional[str] = None) -> Level2SuperEnsemblePredictor:
    """Returns a singleton instance of the Level 2 Super-Ensemble predictor."""
    global _PREDICTOR_CACHE
    if _PREDICTOR_CACHE is None:
        print("⚡ Loading Level 2 Cross-Modality Super-Ensemble (4 Checkpoints)...")
        _PREDICTOR_CACHE = Level2SuperEnsemblePredictor.from_pretrained(
            base_dir=SCRIPT_DIR,
            device=device,
        )
        print(f"✅ Loaded successfully on device: {_PREDICTOR_CACHE.device}")
    return _PREDICTOR_CACHE


def predict_gap(
    smiles: str,
    device: Optional[str] = None,
    is_zero_shot_scaffold: bool = False,
) -> Dict[str, Union[float, str]]:
    """
    High-level convenience function:
    Takes raw SMILES string and returns calibrated DFT gap prediction and error bounds.
    """
    predictor = get_predictor(device=device)
    return predictor.predict_smiles(smiles, is_zero_shot_scaffold=is_zero_shot_scaffold)


def predict_gaps(
    smiles_list: List[str],
    device: Optional[str] = None,
    is_zero_shot_scaffold: bool = False,
) -> List[Dict[str, Union[float, str]]]:
    """
    Batch convenience function:
    Takes a list of SMILES strings and returns predictions for each.
    """
    predictor = get_predictor(device=device)
    return predictor.predict_batch_smiles(smiles_list, is_zero_shot_scaffold=is_zero_shot_scaffold)


def print_prediction_card(res: Dict):
    """Formats and prints an executive summary card for a predicted molecule."""
    print("\n" + "=" * 76)
    print(f"🧬 MOLECULE: {res['smiles']} ({res.get('num_atoms', '?')} atoms)")
    print("=" * 76)
    print(f"  • Predicted DFT HOMO-LUMO Gap  : {res['predicted_dft_gap_ev']:.4f} eV  ({res['predicted_dft_gap_ev'] * 23.0605:.2f} kcal/mol)")
    print(f"  • Semi-Empirical Baseline (xTB): {res['xtb_gap_ev']:.4f} eV  (Δ-ML: {res.get('ml_correction_delta_ev', res.get('ml_delta_ev', 0.0)):+.4f} eV)")
    print("  " + "-" * 72)
    print(f"  • Model A (GF-PaiNN-v2) Pred   : {res['pred_painn_ev']:.4f} eV  (σ = {res['sigma_painn_ev']:.4f} eV)")
    print(f"  • Model B (Q-GraphGPS) Pred    : {res['pred_graphgps_ev']:.4f} eV  (σ = {res['sigma_graphgps_ev']:.4f} eV)")
    print(f"  • Cross-Modality Disagreement  : {res['cross_modality_disagreement_ev']:.4f} eV  (|ŷ_A - ŷ_B|)")
    print("  " + "-" * 72)
    print(f"  • Total Calibrated Uncertainty : {res['sigma_total_ev']:.4f} eV")
    print(f"  • 90% Mondrian Conformal CI    : [{res['conformal_interval_90'][0]:.4f}, {res['conformal_interval_90'][1]:.4f}] eV (±{res['ci90_halfwidth_ev']:.4f} eV)")
    print(f"  • 91.8% Production Conformal CI: [{res['conformal_interval_91_8'][0]:.4f}, {res['conformal_interval_91_8'][1]:.4f}] eV")
    print("  " + "-" * 72)
    print(f"  • Screening Triage Status      : {res['triage_recommendation']}")
    print(f"  • Suggested Action             : {res['suggested_action']}")
    print("=" * 76 + "\n")


def run_benchmark_examples(device: Optional[str] = None):
    """Runs a quick sanity check across common benchmark molecules."""
    demo_molecules = [
        ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
        ("Paracetamol", "CC(=O)Nc1ccc(O)cc1"),
        ("Caffeine", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"),
    ]
    print("\n🔬 Running Level 2 Super-Ensemble Demo on 3 Representative Molecules...\n")
    for name, smi in demo_molecules:
        print(f"👉 Analyzing {name} ('{smi}')...")
        res = predict_gap(smi, device=device)
        print_prediction_card(res)


def main():
    parser = argparse.ArgumentParser(description="Level 2 DFT HOMO-LUMO Gap Prediction (4-Model Super-Ensemble)")
    parser.add_argument("--smiles", "-s", type=str, default=None, help="Input chemical SMILES string")
    parser.add_argument("--input", "-i", type=str, default=None, help="Path to input CSV containing a 'smiles' column")
    parser.add_argument("--output", "-o", type=str, default="level2_predictions.csv", help="Path to save output CSV")
    parser.add_argument("--device", "-d", type=str, default=None, help="Target device: 'cuda' or 'cpu'")
    parser.add_argument("--zero_shot", action="store_true", help="Flag if the input scaffold is out-of-distribution")
    args = parser.parse_args()

    if args.input:
        import pandas as pd
        if not os.path.exists(args.input):
            print(f"❌ Input file not found: {args.input}")
            sys.exit(1)

        df = pd.read_csv(args.input)
        if "smiles" not in df.columns:
            print("❌ Input CSV must contain a 'smiles' column.")
            sys.exit(1)

        predictor = get_predictor(device=args.device)
        print(f"🚀 Processing {len(df)} molecules from {args.input}...")

        records = []
        for idx, smi in enumerate(df["smiles"]):
            try:
                res = predictor.predict_smiles(smi, is_zero_shot_scaffold=args.zero_shot)
                records.append({
                    "smiles": smi,
                    "pred_dft_gap_ev": round(res["predicted_dft_gap_ev"], 4),
                    "pred_painn_ev": round(res["pred_painn_ev"], 4),
                    "pred_graphgps_ev": round(res["pred_graphgps_ev"], 4),
                    "sigma_total_ev": round(res["sigma_total_ev"], 4),
                    "cross_disagreement_ev": round(res["cross_modality_disagreement_ev"], 4),
                    "ci90_lower_ev": round(res["conformal_interval_90"][0], 4),
                    "ci90_upper_ev": round(res["conformal_interval_90"][1], 4),
                    "triage_recommendation": res["triage_recommendation"],
                })
            except Exception as e:
                records.append({
                    "smiles": smi,
                    "pred_dft_gap_ev": None,
                    "error": str(e),
                })
            if (idx + 1) % 50 == 0 or (idx + 1) == len(df):
                print(f"   [{idx + 1}/{len(df)}] completed...")

        out_df = pd.DataFrame(records)
        out_df.to_csv(args.output, index=False)
        print(f"💾 Saved predictions to: {args.output}")

    elif args.smiles:
        res = predict_gap(args.smiles, device=args.device, is_zero_shot_scaffold=args.zero_shot)
        print_prediction_card(res)
    else:
        # Run demo if no arguments provided
        run_benchmark_examples(device=args.device)


if __name__ == "__main__":
    main()
