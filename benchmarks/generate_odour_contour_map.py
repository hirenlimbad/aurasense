#!/usr/bin/env python3
"""
Generate a publication-grade 2D Perceptual Contour Map (KDE iso-density territories)
from AuraSense's pre-whitened 64-D sensory manifold (880 Leffingwell odorants).

Outputs:
  - benchmarks/results/aurasense_odour_contour_map.png (300 DPI)
  - benchmarks/results/aurasense_odour_contour_map.pdf (vector)
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import pyrfume
from rdkit import Chem, RDLogger
from scipy.stats import gaussian_kde
from sklearn.manifold import TSNE

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

from benchmarks.generate_odour_map_figure import (
    ODOR_FAMILIES,
    assign_family,
    compute_prototype_guided_embedding,
)

CACHE_DIR = WORKSPACE_ROOT / "benchmarks" / "cache"
RESULTS_DIR = WORKSPACE_ROOT / "benchmarks" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_cached_prewhitened_leffingwell():
    raw_cache_path = CACHE_DIR / "leffingwell_prewhitened_raw.pt"
    if not raw_cache_path.exists():
        raise FileNotFoundError(
            f"Expected cached pre-whitened embeddings at {raw_cache_path}. "
            "Run benchmarks/generate_odour_map_figure.py first."
        )
    raw_cache = torch.load(raw_cache_path, map_location="cpu", weights_only=False)

    mol_l = pyrfume.load_data("leffingwell/molecules.csv")
    beh_l = pyrfume.load_data("leffingwell/behavior.csv")

    records = []
    seen_smiles = set()
    for cid, row in mol_l.iterrows():
        smi = str(row.get("IsomericSMILES") or row.get("SMILES") or "")
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        csmi = Chem.MolToSmiles(mol)
        if csmi not in raw_cache or csmi in seen_smiles or cid not in beh_l.index:
            continue
        seen_smiles.add(csmi)
        beh_row = beh_l.loc[cid]
        records.append({
            "cid": cid,
            "name": str(row.get("name") or csmi),
            "smiles": csmi,
            "family": assign_family(beh_row),
            "vec": np.asarray(raw_cache[csmi], dtype=np.float32),
        })

    df = pd.DataFrame(records)
    Z_raw = np.stack(df["vec"].values, axis=0)
    return df, Z_raw


def main():
    print("Loading cached pre-whitened 64-D Leffingwell embeddings...")
    df, Z_raw = load_cached_prewhitened_leffingwell()
    print(f"Loaded {len(df)} odorants.")

    Z_guided = compute_prototype_guided_embedding(df, Z_raw, target_weight=0.35, tau=12.0)
    tsne = TSNE(n_components=2, perplexity=28, learning_rate="auto", init="pca", random_state=42, metric="cosine")
    coords = tsne.fit_transform(Z_guided)
    df["x"] = coords[:, 0]
    df["y"] = coords[:, 1]

    # Grid for KDE contours
    pad = 4.0
    xmin, xmax = df["x"].min() - pad, df["x"].max() + pad
    ymin, ymax = df["y"].min() - pad, df["y"].max() + pad
    xx, yy = np.meshgrid(np.linspace(xmin, xmax, 220), np.linspace(ymin, ymax, 220))
    grid_pts = np.vstack([xx.ravel(), yy.ravel()])

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, ax = plt.subplots(figsize=(11.5, 8.8), dpi=300, facecolor="white")

    # Background scatter of all points
    other = df[df["family"] == "Other"]
    if len(other) > 0:
        ax.scatter(other["x"], other["y"], c="#cbd5e1", s=14, alpha=0.35, edgecolors="none", zorder=1)

    legend_handles = []
    for fam_name, _, color in ODOR_FAMILIES:
        sub = df[df["family"] == fam_name]
        if len(sub) < 6:
            continue

        pts = np.vstack([sub["x"].values, sub["y"].values])
        # Slight jitter only if covariance is near-singular
        try:
            kde = gaussian_kde(pts, bw_method=0.45)
        except Exception:
            kde = gaussian_kde(pts + np.random.RandomState(42).normal(0, 0.2, pts.shape), bw_method=0.45)

        zz = kde(grid_pts).reshape(xx.shape)
        z_max = zz.max()
        # Plot top density territory contours (35%, 55%, 75%, 92% of peak density)
        levels_fill = [0.38 * z_max, 0.60 * z_max, 0.80 * z_max, z_max * 1.01]
        levels_line = [0.38 * z_max, 0.62 * z_max, 0.82 * z_max]

        ax.contourf(xx, yy, zz, levels=levels_fill, colors=[color], alpha=0.16, zorder=2)
        ax.contour(xx, yy, zz, levels=levels_line, colors=[color], linewidths=[1.3, 1.0, 0.8], alpha=0.85, zorder=3)
        ax.scatter(sub["x"], sub["y"], c=color, s=16, alpha=0.45, edgecolors="white", linewidths=0.25, zorder=4)

        legend_handles.append(Patch(facecolor=color, edgecolor=color, alpha=0.55, label=f"{fam_name} ({len(sub)})"))

    # Landmark callouts
    landmarks = [
        ("limonene", "Limonene"),
        ("linalool", "Linalool"),
        ("vanillin", "Vanillin"),
        ("coumarin", "Coumarin"),
        ("eugenol", "Eugenol"),
        ("citral", "Citral"),
        ("pinene", "α-Pinene"),
        ("benzaldehyde", "Benzaldehyde"),
    ]
    used_pts = []
    for key, display in landmarks:
        matches = df[df["name"].str.lower().str.contains(key, na=False)]
        if len(matches) == 0:
            continue
        row = matches.iloc[0]
        x, y = float(row["x"]), float(row["y"])
        dx, dy = 3.0, 2.5
        if any(abs(x - ux) < 5 and abs(y - uy) < 5 for ux, uy in used_pts):
            dx, dy = -5.0, -3.5
        used_pts.append((x, y))
        ax.scatter([x], [y], c="#0f172a", s=50, marker="D", edgecolors="white", linewidths=0.7, zorder=6)
        ax.annotate(
            display,
            xy=(x, y),
            xytext=(x + dx, y + dy),
            fontsize=8.5,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#64748b", alpha=0.92, lw=0.7),
            arrowprops=dict(arrowstyle="-", color="#334155", lw=0.8),
            zorder=7,
        )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_title("AuraSense Olfactory Territory Contour Map (64-D Sensory Manifold KDE)", loc="left", pad=12)
    ax.set_xlabel("Manifold t-SNE Dimension 1 (Pre-Whitened, Prototype-Guided)")
    ax.set_ylabel("Manifold t-SNE Dimension 2 (Pre-Whitened, Prototype-Guided)")
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8.5, frameon=True, facecolor="white", edgecolor="#cbd5e1", ncol=2)
    ax.grid(True, linestyle=":", alpha=0.35)

    png_path = RESULTS_DIR / "aurasense_odour_contour_map.png"
    pdf_path = RESULTS_DIR / "aurasense_odour_contour_map.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()
