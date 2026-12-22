#!/usr/bin/env python3
"""Download AuraSense v3 pretrained weights and calibration artifacts from Hugging Face."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_REPO_ID = "hirenlimbad/aura_sense"
ROOT = Path(__file__).resolve().parent

REQUIRED_FILES = [
    "v3_stage1/dft_super_ensemble/gfpainn/gf_painn_v2_seed_42.pt",
    "v3_stage1/dft_super_ensemble/gfpainn/gf_painn_v2_seed_777.pt",
    "v3_stage1/dft_super_ensemble/level2_q_graphgps/q_graphgps_seed_42.pt",
    "v3_stage1/dft_super_ensemble/level2_q_graphgps/q_graphgps_seed_777.pt",
    "v3_stage1/models/escape_predictor_multitask.joblib",
    "v3_stage2/models/best_sensory_manifold.pt",
    "v3_stage3/data/odt_predictor.joblib",
    "v3_stage3/data/v4_semantic_classifier.joblib",
    "v3_stage3/data/zca_whitening_params.pt",
    "v3_stage3/data/hierarchical_conformal_prototypes.pt",
    "v3_stage3/data/residual_readout_params.pt",
    "v3_stage3/data/expanded_perfumer_vocabulary.pt",
    "v3_stage3/data/mixture_psychophysics_params.json",
]


def missing_files(root: Path = ROOT) -> list[str]:
    return [rel for rel in REQUIRED_FILES if not (root / rel).is_file()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_REPO_ID,
        help=f"Hugging Face model repository ID (default: {DEFAULT_REPO_ID})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download weights even if all required files already exist locally.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only check which files are missing without downloading.",
    )
    args = parser.parse_args()

    missing = missing_files()
    if args.check:
        if not missing:
            print(f"All {len(REQUIRED_FILES)} AuraSense weight files are present.")
            return 0
        print(f"Missing {len(missing)}/{len(REQUIRED_FILES)} files:")
        for rel in missing:
            print(f"  - {rel}")
        return 1

    if not missing and not args.force:
        print(f"All {len(REQUIRED_FILES)} AuraSense weight files are already present.")
        return 0

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print(
            "Error: 'huggingface_hub' is not installed. "
            "Install it with: pip install huggingface_hub",
            file=sys.stderr,
        )
        return 1

    target = REQUIRED_FILES if args.force else missing
    print(f"Downloading {len(target)} AuraSense file(s) from {args.repo_id}...")
    try:
        snapshot_download(
            repo_id=args.repo_id,
            local_dir=str(ROOT),
            allow_patterns=target,
        )
    except Exception as exc:
        print(
            f"Download failed from https://huggingface.co/{args.repo_id}: {exc}\n"
            "If the repository is private, run `hf auth login` first.",
            file=sys.stderr,
        )
        return 1

    still_missing = missing_files()
    if still_missing:
        print("Error: some files are still missing after download:", file=sys.stderr)
        for rel in still_missing:
            print(f"  - {rel}", file=sys.stderr)
        return 1

    print(f"Done. All {len(REQUIRED_FILES)} AuraSense weight files are ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
