"""
5-Fold Stimulus-Disjoint Cross-Validation for Ravia 2020 (Olfactory Metamers)
=============================================================================
Evaluates out-of-stimulus generalization on Ravia 2020 by holding out 1 of 5
stimulus folds per run (all pairs touching held-out stimuli are completely unseen
during Stage 2 training), while keeping full multi-task bioassay & semantic training active.
"""

from __future__ import annotations

import json
import logging
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import stats
import torch

STAGE2_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = STAGE2_DIR.parent
for p in [PROJECT_ROOT, STAGE2_DIR]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from v3_stage2.train_stage2 import Stage2System, train_stage2

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("MixtureCV")


def run_ravia_5fold_cv(epochs: int = 18, device: str = "cpu") -> None:
    data_dir = STAGE2_DIR / "data"
    mix_raw = torch.load(data_dir / "stage2_mixture_contrastive_dataset.pt", weights_only=False)
    ravia_samples = [s for s in mix_raw["samples"] if s.get("source") == "ravia_2020"]
    logger.info(f"Running 5-Fold Stimulus-Disjoint CV on Ravia 2020 ({len(ravia_samples)} pairs)...")

    all_preds, all_trues, fold_metrics = [], [], []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_out = Path(tmpdir)
        for fold in range(5):
            res = train_stage2(
                data_dir=data_dir,
                output_dir=tmp_out,
                epochs=epochs,
                patience=6,
                batch_size=48,
                lr=4e-4,
                ravia_cv_fold=fold,
                checkpoint_name=f"cv_fold_{fold}.pt",
                history_name=f"cv_hist_{fold}.json",
                device=device
            )
            ckpt = torch.load(res["ckpt_path"], weights_only=False, map_location=device)
            model = Stage2System(
                raw_dim=729,
                struct_dim=128,
                phys_dim=9,
                hidden_dim=128,
                manifold_dim=64,
                num_m2or_receptors=int(ckpt["num_receptors"]),
                num_semantic_descriptors=int(ckpt["num_semantic_descriptors"]),
                use_gnn=bool(ckpt.get("use_gnn", False)),
            ).to(device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()

            fold_val = [
                s for s in ravia_samples
                if int(s.get("fold_a", -1)) == fold or int(s.get("fold_b", -1)) == fold
            ]
            # Evaluate uniquely unseen-both or fold-val pairs once per pair (assign pair to min(fold_a, fold_b))
            uniq_val = [
                s for s in ravia_samples
                if min(int(s.get("fold_a", -1)), int(s.get("fold_b", -1))) == fold
            ]
            f_preds, f_trues = [], []
            with torch.no_grad():
                for s in uniq_val:
                    oa = model.encode_formula(
                        s["sa"].unsqueeze(0).to(device),
                        s["ba"].unsqueeze(0).to(device),
                        s["ma"].unsqueeze(0).to(device),
                        smiles=[s["smiles_a"]] if "smiles_a" in s else None,
                    )
                    ob = model.encode_formula(
                        s["sb"].unsqueeze(0).to(device),
                        s["bb"].unsqueeze(0).to(device),
                        s["mb"].unsqueeze(0).to(device),
                        smiles=[s["smiles_b"]] if "smiles_b" in s else None,
                    )
                    cos = float((oa["z_manifold_norm"] * ob["z_manifold_norm"]).sum().item())
                    f_preds.append(cos)
                    f_trues.append(float(s["similarity"].item()))

            r_f, _ = stats.pearsonr(f_preds, f_trues) if len(f_preds) >= 5 else (0.0, 1.0)
            rho_f, _ = stats.spearmanr(f_preds, f_trues) if len(f_preds) >= 5 else (0.0, 1.0)
            fold_metrics.append({"fold": fold, "n_pairs": len(f_preds), "pearson_r": float(r_f), "spearman_rho": float(rho_f)})
            all_preds.extend(f_preds)
            all_trues.extend(f_trues)
            logger.info(f"Fold {fold}: n={len(f_preds)}, Ravia r={r_f:.4f}, rho={rho_f:.4f}")

    oof_r, p_r = stats.pearsonr(all_preds, all_trues)
    oof_rho, p_rho = stats.spearmanr(all_preds, all_trues)
    oof_mae = float(np.mean(np.abs(np.clip((np.array(all_preds) + 1.0) / 2.0, 0.0, 1.0) - np.array(all_trues))))
    report = {
        "n_oof_pairs": len(all_preds),
        "oof_pearson_r": round(float(oof_r), 4),
        "oof_spearman_rho": round(float(oof_rho), 4),
        "oof_mae": round(oof_mae, 4),
        "folds": fold_metrics
    }
    out_file = STAGE2_DIR / "models" / "ravia_5fold_cv_report.json"
    with open(out_file, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Out-of-Fold Ravia 5-Fold Stimulus-Disjoint CV (N={len(all_preds)}): r={oof_r:.4f} (p={p_r:.2e}), rho={oof_rho:.4f}, MAE={oof_mae:.4f}")


if __name__ == "__main__":
    run_ravia_5fold_cv(epochs=18, device="cuda" if torch.cuda.is_available() else "cpu")
