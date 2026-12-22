#!/usr/bin/env python3
"""
Generate an editorial-style interactive HTML Principal Odor Contour Map
matching the classic Science / Quanta Principal Odor Map layout:
  - Background: 880 Leffingwell molecules as subtle gray dots (with rich hover)
  - Tinted regions: Broad odor categories (Floral/Sweet, Meaty/Savory, Ethereal/Fresh)
  - Outlined regions: Specific sub-categories (Rose, Balsamic, Caramellic, Meaty, Roasted, Savory, Alcoholic, Fermented, Citrus)
  - Left-side interactive legend key + callout leader lines

Output:
  - benchmarks/results/aurasense_principal_odor_map.html
"""

import json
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
import plotly.graph_objects as go

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

from benchmarks.generate_odour_map_figure import (
    assign_family,
    compute_prototype_guided_embedding,
)

CACHE_DIR = WORKSPACE_ROOT / "benchmarks" / "cache"
RESULTS_DIR = WORKSPACE_ROOT / "benchmarks" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


BROAD_GROUPS = [
    {
        "name": "Floral / Sweet",
        "cols": ["floral", "sweet", "rose", "balsamic", "caramellic"],
        "fill_rgba": "rgba(167, 139, 250, 0.22)",
        "badge_bg": "#ede9fe",
        "badge_border": "#a78bfa",
        "level": 0.45,
        "subs": [
            {"name": "Rose", "cols": ["rose"], "color": "#db2777", "level": 0.56, "dx": 55, "dy": 45},
            {"name": "Balsamic", "cols": ["balsamic"], "color": "#7e22ce", "level": 0.58, "dx": -65, "dy": 50},
            {"name": "Caramellic", "cols": ["caramellic"], "color": "#6366f1", "level": 0.58, "dx": 50, "dy": -55},
        ],
    },
    {
        "name": "Meaty / Savory",
        "cols": ["meaty", "roasted", "savory", "sulfurous", "onion"],
        "fill_rgba": "rgba(251, 146, 60, 0.20)",
        "badge_bg": "#ffedd5",
        "badge_border": "#fb923c",
        "level": 0.44,
        "subs": [
            {"name": "Meaty", "cols": ["meaty"], "color": "#991b1b", "level": 0.56, "dx": 70, "dy": 20},
            {"name": "Roasted", "cols": ["roasted"], "color": "#ea580c", "level": 0.56, "dx": 75, "dy": -25},
            {"name": "Savory", "cols": ["savory"], "color": "#d97706", "level": 0.58, "dx": -75, "dy": 25},
        ],
    },
    {
        "name": "Ethereal / Fresh",
        "cols": ["ethereal", "alcoholic", "fermented", "winey", "citrus"],
        "fill_rgba": "rgba(134, 239, 172, 0.22)",
        "badge_bg": "#dcfce7",
        "badge_border": "#4ade80",
        "level": 0.45,
        "subs": [
            {"name": "Alcoholic", "cols": ["alcoholic"], "color": "#0d9488", "level": 0.58, "dx": -70, "dy": -40},
            {"name": "Fermented", "cols": ["fermented"], "color": "#4d7c0f", "level": 0.58, "dx": -75, "dy": 0},
            {"name": "Citrus", "cols": ["citrus"], "color": "#0284c7", "level": 0.56, "dx": 60, "dy": 45},
        ],
    },
]


def load_data():
    raw_cache_path = CACHE_DIR / "leffingwell_prewhitened_raw.pt"
    if not raw_cache_path.exists():
        raise FileNotFoundError(
            f"Missing {raw_cache_path}. Run benchmarks/generate_odour_map_figure.py first."
        )
    raw_cache = torch.load(raw_cache_path, map_location="cpu", weights_only=False)
    mol_l = pyrfume.load_data("leffingwell/molecules.csv")
    beh_l = pyrfume.load_data("leffingwell/behavior.csv")

    records = []
    seen = set()
    for cid, row in mol_l.iterrows():
        smi = str(row.get("IsomericSMILES") or row.get("SMILES") or "")
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        csmi = Chem.MolToSmiles(mol)
        if csmi not in raw_cache or csmi in seen or cid not in beh_l.index:
            continue
        seen.add(csmi)
        brow = beh_l.loc[cid]
        active = [c for c in beh_l.columns if float(brow[c]) > 0.5]
        records.append({
            "cid": cid,
            "name": str(row.get("name") or csmi),
            "smiles": csmi,
            "family": assign_family(brow),
            "tags": ", ".join(active[:6]) if active else "unlabeled",
            "vec": np.asarray(raw_cache[csmi], dtype=np.float32),
            "beh": brow,
        })

    df = pd.DataFrame(records)
    Z_raw = np.stack(df["vec"].values, axis=0)
    return df, Z_raw, beh_l


def extract_contour_polygons(x_pts, y_pts, xx, yy, level_frac=0.5, bw=0.45):
    pts = np.vstack([x_pts, y_pts])
    try:
        kde = gaussian_kde(pts, bw_method=bw)
    except Exception:
        kde = gaussian_kde(pts + np.random.RandomState(42).normal(0, 0.08, pts.shape), bw_method=bw)
    grid = np.vstack([xx.ravel(), yy.ravel()])
    zz = kde(grid).reshape(xx.shape)
    z_max = float(zz.max())
    level_val = level_frac * z_max

    fig_tmp, ax_tmp = plt.subplots()
    cs = ax_tmp.contour(xx, yy, zz, levels=[level_val])
    polys = []
    if hasattr(cs, "allsegs") and len(cs.allsegs) > 0:
        for seg in cs.allsegs[0]:
            if len(seg) >= 6:
                polys.append((seg[:, 0], seg[:, 1]))
    elif hasattr(cs, "collections"):
        for col in cs.collections:
            for p in col.get_paths():
                v = p.vertices
                if len(v) >= 6:
                    polys.append((v[:, 0], v[:, 1]))
    plt.close(fig_tmp)

    # Also return peak (x, y) for clean label anchor
    peak_idx = np.unravel_index(np.argmax(zz), zz.shape)
    peak_x = float(xx[peak_idx])
    peak_y = float(yy[peak_idx])
    return polys, peak_x, peak_y


def main():
    print("Loading 880 pre-whitened Leffingwell molecules...")
    df, Z_raw, _ = load_data()

    Z_guided = compute_prototype_guided_embedding(df, Z_raw, target_weight=0.35, tau=12.0)
    tsne = TSNE(n_components=2, perplexity=28, learning_rate="auto", init="pca", random_state=42, metric="cosine")
    coords = tsne.fit_transform(Z_guided)

    # Standardize to clean [-2.5, 2.5]-like coordinate scale for readability
    coords_std = (coords - coords.mean(axis=0)) / (coords.std(axis=0) + 1e-8)
    df["x"] = coords_std[:, 0]
    df["y"] = coords_std[:, 1]

    pad = 0.45
    xmin, xmax = float(df["x"].min() - pad), float(df["x"].max() + pad)
    ymin, ymax = float(df["y"].min() - pad), float(df["y"].max() + pad)
    xx, yy = np.meshgrid(np.linspace(xmin, xmax, 200), np.linspace(ymin, ymax, 200))

    fig = go.Figure()

    # 1. Background gray molecule dots
    hover_texts = [
        f"<b>{r['name']}</b><br>Tags: {r['tags']}<br>SMILES: <code>{r['smiles']}</code><br>Coords: ({r['x']:.2f}, {r['y']:.2f})"
        for _, r in df.iterrows()
    ]
    fig.add_trace(go.Scatter(
        x=df["x"],
        y=df["y"],
        mode="markers",
        name="Molecules (n=880)",
        marker=dict(size=5, color="rgba(100, 116, 139, 0.38)", line=dict(width=0)),
        text=hover_texts,
        hoverinfo="text",
        showlegend=False,
    ))

    # 2. Broad Categories (soft tinted filled polygons) & Sub-Categories (crisp outlined contours)
    annotations = []
    beh_df = pd.DataFrame(list(df["beh"].values))

    for grp in BROAD_GROUPS:
        mask_broad = np.zeros(len(df), dtype=bool)
        for col in grp["cols"]:
            if col in beh_df.columns:
                mask_broad |= (beh_df[col].values > 0.5)
        if mask_broad.sum() >= 10:
            polys, _, _ = extract_contour_polygons(
                df.loc[mask_broad, "x"].values,
                df.loc[mask_broad, "y"].values,
                xx, yy,
                level_frac=grp["level"],
                bw=0.52,
            )
            for idx_p, (px, py) in enumerate(polys):
                fig.add_trace(go.Scatter(
                    x=np.append(px, px[0]),
                    y=np.append(py, py[0]),
                    mode="lines",
                    fill="toself",
                    fillcolor=grp["fill_rgba"],
                    line=dict(width=0),
                    name=grp["name"],
                    legendgroup=grp["name"],
                    showlegend=False,
                    hoverinfo="skip",
                ))

        for sub in grp["subs"]:
            mask_sub = np.zeros(len(df), dtype=bool)
            for col in sub["cols"]:
                if col in beh_df.columns:
                    mask_sub |= (beh_df[col].values > 0.5)
            n_sub = int(mask_sub.sum())
            if n_sub < 8:
                continue
            polys, peak_x, peak_y = extract_contour_polygons(
                df.loc[mask_sub, "x"].values,
                df.loc[mask_sub, "y"].values,
                xx, yy,
                level_frac=sub["level"],
                bw=0.45,
            )
            # Pick largest polygon for callout anchor
            anchor_x, anchor_y = peak_x, peak_y
            if polys:
                biggest = max(polys, key=lambda p: len(p[0]))
                # Anchor on edge point closest to label direction
                target_idx = int(np.argmax(biggest[0] * np.sign(sub["dx"]) + biggest[1] * np.sign(sub["dy"])))
                anchor_x = float(biggest[0][target_idx])
                anchor_y = float(biggest[1][target_idx])

            for idx_p, (px, py) in enumerate(polys):
                fig.add_trace(go.Scatter(
                    x=np.append(px, px[0]),
                    y=np.append(py, py[0]),
                    mode="lines",
                    line=dict(color=sub["color"], width=2.5),
                    name=f"{sub['name']} ({n_sub})",
                    legendgroup=grp["name"],
                    showlegend=True if idx_p == 0 else False,
                    hovertemplate=f"<b>{sub['name']}</b> ({n_sub} molecules)<br>Broad Group: {grp['name']}<extra></extra>",
                ))

            annotations.append(dict(
                x=anchor_x,
                y=anchor_y,
                xref="x",
                yref="y",
                text=f"<b>{sub['name']}</b>",
                showarrow=True,
                arrowhead=0,
                arrowsize=1,
                arrowwidth=1.4,
                arrowcolor=sub["color"],
                ax=sub["dx"],
                ay=sub["dy"],
                font=dict(size=12, color=sub["color"], family="Inter, Arial, sans-serif"),
                bgcolor="rgba(255,255,255,0.88)",
                bordercolor=sub["color"],
                borderwidth=1,
                borderpad=3,
            ))

    fig.update_layout(
        template="plotly_white",
        width=920,
        height=720,
        margin=dict(l=60, r=30, t=30, b=55),
        xaxis=dict(
            title="Manifold Axis 1 (Pre-Whitened, Prototype-Guided)",
            range=[xmin, xmax],
            showgrid=True,
            gridcolor="rgba(226, 232, 240, 0.5)",
            zeroline=False,
        ),
        yaxis=dict(
            title="Manifold Axis 2 (Pre-Whitened, Prototype-Guided)",
            range=[ymin, ymax],
            showgrid=True,
            gridcolor="rgba(226, 232, 240, 0.5)",
            zeroline=False,
        ),
        annotations=annotations,
        legend=dict(
            title=dict(text="Sub-Categories (Click to Toggle)"),
            orientation="v",
            yanchor="top",
            y=0.98,
            xanchor="left",
            x=1.02,
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor="#e2e8f0",
            borderwidth=1,
        ),
        hovermode="closest",
    )

    plot_html = fig.to_html(full_html=False, include_plotlyjs="cdn")

    # Build editorial wrapper HTML matching the reference figure style
    legend_cards_html = ""
    for grp in BROAD_GROUPS:
        subs_html = "".join(
            f'<div class="sub-item"><span class="ring" style="border-color:{s["color"]};"></span><span>{s["name"]}</span></div>'
            for s in grp["subs"]
        )
        legend_cards_html += f"""
        <div class="group-card">
          <div class="broad-pill" style="background:{grp['badge_bg']}; border-color:{grp['badge_border']};">{grp['name']}</div>
          <div class="sub-list">{subs_html}</div>
        </div>
        """

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>AuraSense Principal Odor Contour Map</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: #ffffff;
      color: #0f172a;
      max-width: 1280px;
      margin: 24px auto;
      padding: 0 24px;
    }}
    .header h1 {{
      font-size: 1.75rem;
      margin: 0 0 8px 0;
      letter-spacing: -0.02em;
    }}
    .header p {{
      margin: 0 0 10px 0;
      color: #334155;
      line-height: 1.5;
      max-width: 880px;
      font-size: 0.98rem;
    }}
    .layout {{
      display: flex;
      gap: 24px;
      align-items: flex-start;
      margin-top: 16px;
    }}
    .sidebar {{
      width: 240px;
      flex-shrink: 0;
      font-size: 0.88rem;
      color: #334155;
      border-right: 1px solid #e2e8f0;
      padding-right: 18px;
    }}
    .dot-key {{
      display: flex;
      align-items: center;
      gap: 8px;
      margin-bottom: 16px;
      padding: 8px 10px;
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 6px;
    }}
    .gray-dot {{
      width: 9px;
      height: 9px;
      border-radius: 50%;
      background: #64748b;
      opacity: 0.6;
      flex-shrink: 0;
    }}
    .group-card {{
      margin-bottom: 14px;
    }}
    .broad-pill {{
      display: inline-block;
      padding: 4px 10px;
      border-radius: 6px;
      border: 1px solid;
      font-weight: 600;
      color: #0f172a;
      margin-bottom: 6px;
    }}
    .sub-list {{
      padding-left: 10px;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }}
    .sub-item {{
      display: flex;
      align-items: center;
      gap: 7px;
      font-size: 0.84rem;
    }}
    .ring {{
      width: 10px;
      height: 10px;
      border-radius: 50%;
      border: 2.5px solid;
      display: inline-block;
    }}
    .chart-wrap {{
      flex: 1;
      min-width: 0;
    }}
  </style>
</head>
<body>
  <div class="header">
    <h1>AuraSense Principal Odor Contour Map</h1>
    <p>
      Interactive 2D projection of <b>880 curated Leffingwell / GoodScents odorants</b> from AuraSense's pre-whitened
      <b>64-D biophysical sensory manifold</b>. Hover over any gray dot to inspect the molecule's name, SMILES, and human odor labels,
      or click sub-categories in the plot legend to toggle contours.
    </p>
  </div>
  <div class="layout">
    <div class="sidebar">
      <div class="dot-key">
        <span class="gray-dot"></span>
        <span>Each gray dot represents a molecule (n = 880)</span>
      </div>
      <p style="margin: 0 0 10px 0;"><b>Tinted areas</b> indicate high concentrations of broad odor categories:</p>
      {legend_cards_html}
      <p style="margin-top: 12px; font-size: 0.82rem; color: #475569;">
        <b>Outlined areas</b> indicate high concentrations of the named sub-categories.
      </p>
    </div>
    <div class="chart-wrap">
      {plot_html}
    </div>
  </div>
</body>
</html>
"""

    out_path = RESULTS_DIR / "aurasense_principal_odor_map.html"
    out_path.write_text(full_html, encoding="utf-8")
    print(f"Saved interactive HTML contour map: {out_path}")


if __name__ == "__main__":
    main()
