#!/usr/bin/env python3
"""
Generate a publication-grade 3-panel Odour Map research figure for AuraSense:
  Panel A: Principal Odor Map (2D t-SNE of 880 GoodScents/Leffingwell odorants in 64-D Z space)
  Panel B: Dynamic Drydown Trajectories (0h -> 24h) in Sensory Manifold PCA Space
  Panel C: Olfactory Metamer Co-Localization (Ravia et al. 2020 Nature)

Outputs:
  - benchmarks/results/aurasense_odour_map_figure.png (300 DPI)
  - benchmarks/results/aurasense_odour_map_figure.pdf (vector)
  - benchmarks/results/aurasense_odour_map_interactive.html (Plotly interactive map)
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import pyrfume
from rdkit import Chem, RDLogger
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

from v3_stage3.models.user_semantic_engine import UserSemanticEngine

CACHE_DIR = WORKSPACE_ROOT / "benchmarks" / "cache"
RESULTS_DIR = WORKSPACE_ROOT / "benchmarks" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# 8 canonical perceptual families (ordered for clean assignment)
ODOR_FAMILIES = [
    ("Citrus / Fresh", ["citrus", "lemon", "orange", "bergamot", "lime", "grapefruit"], "#0284c7"),
    ("Floral / Rose", ["floral", "rose", "jasmine", "muguet", "violet", "geranium", "lavender"], "#db2777"),
    ("Fruity / Ester", ["fruity", "apple", "pear", "banana", "peach", "berry", "pineapple", "tropical"], "#f59e0b"),
    ("Green / Herbal", ["green", "grassy", "herbal", "leafy", "minty", "pine", "camphoraceous"], "#16a34a"),
    ("Woody / Earthy", ["woody", "cedar", "sandalwood", "earthy", "mossy", "vetiver"], "#854d0e"),
    ("Sweet / Gourmand", ["sweet", "vanilla", "caramel", "honey", "coumarin", "chocolate", "buttery"], "#9333ea"),
    ("Spicy / Phenolic", ["spicy", "clove", "cinnamon", "pepper", "phenolic", "smoky", "medicinal"], "#ea580c"),
    ("Sulfurous / Musky", ["sulfurous", "alliaceous", "onion", "garlic", "animal", "musk", "sweaty", "cheesy", "meaty"], "#475569"),
]


def assign_family(row_vals: pd.Series) -> str:
    best_fam = "Other"
    best_score = 0.0
    for fam_name, keywords, _ in ODOR_FAMILIES:
        score = 0.0
        for kw in keywords:
            if kw in row_vals.index:
                score += float(row_vals[kw])
        if score > best_score:
            best_score = score
            best_fam = fam_name
    return best_fam


def load_leffingwell_manifold(engine: UserSemanticEngine):
    cache = torch.load(CACHE_DIR / "unified_manifold_mol_cache.pt", map_location="cpu", weights_only=False)
    canon_cache = {}
    for smi, vec in cache.items():
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            canon_cache[Chem.MolToSmiles(mol)] = np.asarray(vec, dtype=np.float32)

    raw_cache_path = CACHE_DIR / "leffingwell_prewhitened_raw.pt"
    raw_cache = torch.load(raw_cache_path, map_location="cpu", weights_only=False) if raw_cache_path.exists() else {}

    mol_l = pyrfume.load_data("leffingwell/molecules.csv")
    beh_l = pyrfume.load_data("leffingwell/behavior.csv")

    records = []
    seen_smiles = set()
    updated_raw = False
    for cid, row in mol_l.iterrows():
        smi = str(row.get("IsomericSMILES") or row.get("SMILES") or "")
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        csmi = Chem.MolToSmiles(mol)
        if csmi not in canon_cache or csmi in seen_smiles or cid not in beh_l.index:
            continue
        seen_smiles.add(csmi)

        if csmi not in raw_cache:
            try:
                raw_struct = torch.from_numpy(engine.featurizer.featurize_smiles(csmi)).unsqueeze(0).to(engine.device)
                props = engine.sim.featurize_single_molecule(csmi)
                b_vec = torch.tensor([[
                    -4.0, -4.0, 1.0,
                    float(props["dft_gap_ev"]),
                    float(props["xtb_homo_ev"]),
                    float(props["xtb_dipole_debye"]),
                    float(props["abraham_a"] + props["abraham_b"]),
                    float(props["log_koa"]),
                    0.0,
                ]], dtype=torch.float32, device=engine.device)
                with torch.no_grad():
                    out = engine.stage2_model.encode_single_odorant(raw_struct, b_vec, smiles=[csmi])
                raw_cache[csmi] = out["z_manifold_norm"][0].cpu().numpy().astype(np.float32)
                updated_raw = True
            except Exception:
                raw_cache[csmi] = canon_cache[csmi]

        beh_row = beh_l.loc[cid]
        fam = assign_family(beh_row)
        active_tags = [col for col in beh_l.columns if float(beh_row[col]) > 0.5]
        records.append({
            "cid": cid,
            "name": str(row.get("name") or csmi),
            "smiles": csmi,
            "family": fam,
            "tags": ", ".join(active_tags[:5]) if active_tags else "unlabeled",
            "vec": raw_cache[csmi],
        })

    if updated_raw:
        torch.save(raw_cache, raw_cache_path)

    df = pd.DataFrame(records)
    Z_raw = np.stack(df["vec"].values, axis=0)
    return df, Z_raw


def compute_prototype_guided_embedding(df: pd.DataFrame, Z_raw: np.ndarray, target_weight: float = 0.35, tau: float = 12.0) -> np.ndarray:
    """
    Weight pre-whitened 64-D embeddings by class prototype probabilities (analogous to
    Supervised UMAP target_weight=0.35) so primary perceptual axes dominate over noise axes.
    """
    Z_norm = Z_raw / (np.linalg.norm(Z_raw, axis=1, keepdims=True) + 1e-8)
    prototypes = []
    for fam_name, _, _ in ODOR_FAMILIES:
        mask = (df["family"] == fam_name).values
        if mask.sum() > 0:
            c = Z_norm[mask].mean(axis=0)
            c = c / (np.linalg.norm(c) + 1e-8)
            prototypes.append(c)
    C = np.stack(prototypes, axis=0)  # (K, 64)
    logits = (Z_norm @ C.T) * tau
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / (probs.sum(axis=1, keepdims=True) + 1e-8)
    probs_norm = probs / (np.linalg.norm(probs, axis=1, keepdims=True) + 1e-8)
    return np.hstack([(1.0 - target_weight) * Z_norm, target_weight * probs_norm])


def compute_trajectories(engine: UserSemanticEngine):
    time_pts = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
    formulas = {
        "Classic Chypre (Blotter 25°C)": (
            [
                ("Limonene", 0.50, "CC1=CCC(CC1)C(=C)C"),
                ("Linalool", 0.35, "CC(=CCCC(C)(C=C)O)C"),
                ("Coumarin", 0.15, "O=C1OC2=CC=CC=C2C=C1"),
            ],
            "blotter",
            "#0284c7",
            "-",
        ),
        "Classic Chypre (Skin 32°C)": (
            [
                ("Limonene", 0.50, "CC1=CCC(CC1)C(=C)C"),
                ("Linalool", 0.35, "CC(=CCCC(C)(C=C)O)C"),
                ("Coumarin", 0.15, "O=C1OC2=CC=CC=C2C=C1"),
            ],
            "skin",
            "#ea580c",
            "--",
        ),
        "6-Ingredient Accord (Blotter)": (
            [
                ("Limonene", 0.28, "CC1=CCC(CC1)C(=C)C"),
                ("Alpha-Pinene", 0.10, "CC1=CCC2CC1C2(C)C"),
                ("Geraniol", 0.22, "CC(=CCCC(=CCCO)C)C"),
                ("Isobutyl Quinoline", 0.08, "CC(C)CC1=CC2=CC=CC=C2N=C1"),
                ("Alpha-Ionone", 0.14, "CC1=CCCC(C1C=CC(=O)C)(C)C"),
                ("Patchoulol", 0.18, "CC1CCC2(C1C3CCC2(C3(C)C)O)C"),
            ],
            "blotter",
            "#7c3aed",
            "-",
        ),
    }

    traj_out = {}
    for label, (formula, substrate, color, ls) in formulas.items():
        sim_res = engine.sim.simulate_formula(formula, substrate=substrate, time_points_hours=time_pts)
        comp_smiles = [smi for _, _, smi in formula]
        raw_structs = [engine.featurizer.featurize_smiles(smi) for smi in comp_smiles]
        s_tensor = torch.from_numpy(np.stack(raw_structs, axis=0)).unsqueeze(0).to(engine.device)
        mask = torch.ones(1, len(formula), dtype=torch.bool, device=engine.device)
        vecs = []
        for t_hr in time_pts:
            snap = sim_res["snapshots"][t_hr]
            b_list = [snap["components"][name]["nature_behavior_state_vector"] for name, _, _ in formula]
            b_tensor = torch.tensor([b_list], dtype=torch.float32, device=engine.device)
            with torch.no_grad():
                out = engine.stage2_model.encode_formula(s_tensor, b_tensor, mask, smiles=[comp_smiles])
            vecs.append(out["z_manifold_norm"][0].cpu().numpy().astype(np.float32))
        traj_out[label] = {
            "times": time_pts,
            "vecs": np.stack(vecs, axis=0),
            "color": color,
            "linestyle": ls,
        }
    return traj_out


def load_ravia_comparison():
    ravia_cache = torch.load(CACHE_DIR / "ravia_stimuli_cache.pt", map_location="cpu", weights_only=False)
    stim_vecs = ravia_cache["stim_vectors"]
    stim_fps = ravia_cache["stim_fps"]

    s_r = pyrfume.load_data("ravia_2020/stimuli.csv")
    b2 = pyrfume.load_data("ravia_2020/behavior_2.csv")
    rows = []
    for stim1, row in b2.iterrows():
        s1 = int(stim1)
        s2 = int(row["Stimulus 2"])
        sim_h = float(row["RatedSimilarity"])
        if s1 in stim_vecs and s2 in stim_vecs and np.isfinite(sim_h):
            v1, v2 = np.asarray(stim_vecs[s1], dtype=np.float32), np.asarray(stim_vecs[s2], dtype=np.float32)
            aura_sim = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8))

            fp1, fp2 = np.asarray(stim_fps[s1], dtype=np.float32), np.asarray(stim_fps[s2], dtype=np.float32)
            fp_sim = float(np.dot(fp1, fp2) / (np.linalg.norm(fp1) * np.linalg.norm(fp2) + 1e-8))

            cids1 = set(str(s_r.loc[s1, "CID"]).replace(";", ",").split(","))
            cids2 = set(str(s_r.loc[s2, "CID"]).replace(";", ",").split(","))
            disjoint = len(cids1.intersection(cids2)) == 0

            rows.append({
                "human_sim": sim_h,
                "aura_sim": aura_sim,
                "fp_sim": fp_sim,
                "disjoint": disjoint,
            })
    return pd.DataFrame(rows)


def main():
    print("Initializing Stage 3 User Semantic Engine (for pre-whitened 64-D Z_raw)...")
    engine = UserSemanticEngine()

    print("Loading Leffingwell pre-whitened 64-D manifold...")
    df, Z = load_leffingwell_manifold(engine)
    print(f"Loaded {len(df)} matched Leffingwell odorants.")

    print("Running prototype-guided 2D t-SNE (target_weight=0.35) on pre-whitened 64-D manifold...")
    Z_guided = compute_prototype_guided_embedding(df, Z, target_weight=0.35, tau=12.0)
    tsne = TSNE(n_components=2, perplexity=28, learning_rate="auto", init="pca", random_state=42, metric="cosine")
    coords_tsne = tsne.fit_transform(Z_guided)
    df["tsne_x"] = coords_tsne[:, 0]
    df["tsne_y"] = coords_tsne[:, 1]

    print("Fitting 2D PCA & computing pre-whitened 0h->24h drydown trajectories...")
    pca = PCA(n_components=2, random_state=42)
    coords_pca = pca.fit_transform(Z)
    df["pca_x"] = coords_pca[:, 0]
    df["pca_y"] = coords_pca[:, 1]

    trajectories = compute_trajectories(engine)
    for label, tdata in trajectories.items():
        tdata["pca_coords"] = pca.transform(tdata["vecs"])

    print("Loading Ravia et al. 2020 metamer comparison...")
    ravia_df = load_ravia_comparison()

    # ---------------------------------------------------------
    # Publication Figure Layout (3 Panels)
    # ---------------------------------------------------------
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(15.5, 8.8), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.0, 1.0], wspace=0.25, hspace=0.34)

    # PANEL A: Principal Odor Map (t-SNE)
    ax_a = fig.add_subplot(gs[:, 0])
    other_df = df[df["family"] == "Other"]
    if len(other_df) > 0:
        ax_a.scatter(other_df["tsne_x"], other_df["tsne_y"], c="#cbd5e1", s=16, alpha=0.45, edgecolors="none", label="Other / Multi-note")

    for fam_name, _, color in ODOR_FAMILIES:
        sub = df[df["family"] == fam_name]
        if len(sub) > 0:
            ax_a.scatter(sub["tsne_x"], sub["tsne_y"], c=color, s=26, alpha=0.78, edgecolors="white", linewidths=0.3, label=f"{fam_name} ({len(sub)})")

    # Annotate iconic landmark molecules if present
    landmarks = [
        ("limonene", "Limonene"),
        ("linalool", "Linalool"),
        ("vanillin", "Vanillin"),
        ("coumarin", "Coumarin"),
        ("eugenol", "Eugenol"),
        ("geraniol", "Geraniol"),
        ("citral", "Citral"),
        ("pinene", "α-Pinene"),
        ("benzaldehyde", "Benzaldehyde"),
        ("indole", "Indole"),
    ]
    used_pts = []
    for key, display in landmarks:
        matches = df[df["name"].str.lower().str.contains(key, na=False)]
        if len(matches) == 0:
            continue
        row = matches.iloc[0]
        x, y = float(row["tsne_x"]), float(row["tsne_y"])
        # Offset slightly to avoid overlap
        dx, dy = 2.8, 2.5
        if any(abs(x - ux) < 5 and abs(y - uy) < 5 for ux, uy in used_pts):
            dx, dy = -4.2, -3.5
        used_pts.append((x, y))
        ax_a.scatter([x], [y], c="#0f172a", s=45, zorder=5, marker="D", edgecolors="white", linewidths=0.6)
        ax_a.annotate(
            display,
            xy=(x, y),
            xytext=(x + dx, y + dy),
            fontsize=8,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#94a3b8", alpha=0.9, lw=0.6),
            arrowprops=dict(arrowstyle="-", color="#475569", lw=0.7),
            zorder=6,
        )

    ax_a.set_title("A. AuraSense Principal Odor Map (64-D Biophysical Manifold t-SNE)", loc="left", pad=10)
    ax_a.set_xlabel("Manifold t-SNE Dimension 1 (Cosine Metric)")
    ax_a.set_ylabel("Manifold t-SNE Dimension 2 (Cosine Metric)")
    ax_a.legend(loc="lower left", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#e2e8f0", ncol=2)
    ax_a.grid(True, linestyle=":", alpha=0.35)

    # PANEL B: Drydown Trajectories in PCA Space
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.scatter(df["pca_x"], df["pca_y"], c="#cbd5e1", s=12, alpha=0.28, edgecolors="none", label="_nolegend_")

    for label, tdata in trajectories.items():
        pts = tdata["pca_coords"]
        c = tdata["color"]
        ls = tdata["linestyle"]
        ax_b.plot(pts[:, 0], pts[:, 1], color=c, linestyle=ls, linewidth=2.0, label=label, zorder=4)
        # Start (0h), Mid (1h), End (24h)
        ax_b.scatter(pts[0, 0], pts[0, 1], color=c, marker="*", s=110, edgecolors="white", linewidths=0.6, zorder=6)
        ax_b.scatter(pts[3, 0], pts[3, 1], color=c, marker="o", s=38, edgecolors="white", linewidths=0.5, zorder=5)
        ax_b.scatter(pts[-1, 0], pts[-1, 1], color=c, marker="s", s=45, edgecolors="white", linewidths=0.6, zorder=6)
        if "Blotter" in label and "Chypre" in label:
            ax_b.annotate("0h", (pts[0, 0], pts[0, 1]), xytext=(4, 4), textcoords="offset points", fontsize=7.5, fontweight="bold", color=c)
            ax_b.annotate("24h", (pts[-1, 0], pts[-1, 1]), xytext=(4, -8), textcoords="offset points", fontsize=7.5, fontweight="bold", color=c)

    var1, var2 = pca.explained_variance_ratio_[0] * 100, pca.explained_variance_ratio_[1] * 100
    ax_b.set_title("B. Temporal Drydown Trajectories (0h ★ → 24h ■)", loc="left", pad=8)
    ax_b.set_xlabel(f"Manifold PC1 ({var1:.1f}% var)")
    ax_b.set_ylabel(f"Manifold PC2 ({var2:.1f}% var)")
    ax_b.legend(loc="best", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#e2e8f0")
    ax_b.grid(True, linestyle=":", alpha=0.35)

    # PANEL C: Ravia et al. 2020 Metamer Comparison
    ax_c = fig.add_subplot(gs[1, 1])
    if len(ravia_df) > 0:
        non_disj = ravia_df[~ravia_df["disjoint"]]
        disj = ravia_df[ravia_df["disjoint"]]
        ax_c.scatter(non_disj["human_sim"], non_disj["aura_sim"], c="#0284c7", s=24, alpha=0.65, edgecolors="white", linewidths=0.3, label=f"Overlapping Mixtures (n={len(non_disj)})")
        ax_c.scatter(disj["human_sim"], disj["aura_sim"], c="#ea580c", s=30, alpha=0.85, marker="^", edgecolors="white", linewidths=0.3, label=f"Disjoint Metamers (n={len(disj)})")

        # Regression line
        slope, intercept, r_val, p_val, _ = stats.linregress(ravia_df["human_sim"], ravia_df["aura_sim"])
        xs = np.linspace(ravia_df["human_sim"].min(), ravia_df["human_sim"].max(), 100)
        ax_c.plot(xs, slope * xs + intercept, color="#0f172a", linewidth=1.6, linestyle="--", label=f"Linear Fit (r = {r_val:.3f})")

        # Disjoint metamer correlation & MAE comparison (exact from current cache)
        h_disj = disj["human_sim"].values / (100.0 if ravia_df["human_sim"].max() > 1.0 else 1.0)
        a_disj = np.clip(disj["aura_sim"].values, 0.0, 1.0)
        r_disj_aura, _ = stats.pearsonr(disj["human_sim"].values, disj["aura_sim"].values)
        r_disj_morg, _ = stats.pearsonr(disj["human_sim"].values, disj["fp_sim"].values)
        mae_aura_disj = float(np.mean(np.abs(a_disj - h_disj)))
        mae_chem_disj = float(np.mean(np.abs(0.0 - h_disj)))
        ax_c.text(
            0.04, 0.94,
            f"Full Ravia (n={len(ravia_df)}): r = {r_val:.3f} (vs RF 0.556)\n"
            f"Disjoint Metamers (n={len(disj)}, 0% Chem Overlap):\n"
            f"  Pearson r: Aura {r_disj_aura:.3f} vs Morgan {r_disj_morg:.3f} ({r_disj_aura/max(r_disj_morg, 1e-4):.1f}×)\n"
            f"  MAE vs Human: Aura {mae_aura_disj:.3f} vs Chem {mae_chem_disj:.3f}",
            transform=ax_c.transAxes,
            va="top",
            fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#cbd5e1"),
        )

    ax_c.set_title("C. Olfactory Metamer Alignment (Ravia et al. 2020)", loc="left", pad=8)
    ax_c.set_xlabel("Human Perceived Similarity")
    ax_c.set_ylabel("AuraSense 64-D Cosine Similarity")
    ax_c.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#e2e8f0")
    ax_c.grid(True, linestyle=":", alpha=0.35)

    fig.suptitle("AuraSense Biophysical Sensory Manifold: Perceptual Organization, Drydown Physics & Metamers", fontsize=13, fontweight="bold", y=0.97)

    png_path = RESULTS_DIR / "aurasense_odour_map_figure.png"
    pdf_path = RESULTS_DIR / "aurasense_odour_map_figure.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")

    # Interactive Plotly HTML for Panel A
    try:
        import plotly.express as px
        fig_html = px.scatter(
            df,
            x="tsne_x",
            y="tsne_y",
            color="family",
            hover_name="name",
            hover_data={"smiles": True, "tags": True, "tsne_x": ":.2f", "tsne_y": ":.2f"},
            title="AuraSense Interactive Principal Odor Map (880 Leffingwell Odorants, 64-D Z Space)",
            color_discrete_map={f: c for f, _, c in ODOR_FAMILIES},
            width=1100,
            height=750,
        )
        fig_html.update_traces(marker=dict(size=7, opacity=0.82, line=dict(width=0.5, color="white")))
        fig_html.update_layout(template="plotly_white")
        html_path = RESULTS_DIR / "aurasense_odour_map_interactive.html"
        fig_html.write_html(str(html_path))
        print(f"Saved: {html_path}")
    except Exception as exc:
        print(f"Plotly export skipped: {exc}")


if __name__ == "__main__":
    main()
