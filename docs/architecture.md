# AuraSense — Machine Learning Architecture

This document describes **only the machine learning components** of AuraSense—the neural networks, tree ensembles, representation spaces, training objectives, and statistical calibration layers that map molecular structures (`SMILES`) and formulation ratios into time-evolving olfactory predictions. *(Non-ML physics solvers such as UNIFAC and the evaporation ODE are treated solely as an interface producing the 9-D biophysical state vector $b_i(t)$.)*

---

## End-to-End ML Dataflow

```mermaid
flowchart TD
    S["Input: SMILES + Formulation Ratios"] --> L2["1. Quantum Super-Ensemble\nGF-PaiNN-v2 (x2) + Q-GraphGPS (x2)\n-> ΔE_DFT, E_HOMO, E_LUMO, μ"]
    S --> S1["2. Thermodynamic Property Ensemble\n6 Chained Scaffold-CV GBDT + ExtraTrees\n-> Tb, Tm, log VP, A, B, log Koa"]
    L2 --> PHYS["Physical Transport Interface\n-> Biophysical State b_i(t) in R^9"]
    S1 --> PHYS

    S --> ENC["3A. Hybrid Structural Backbone\n729-D Tabular MLP + 4-Layer GINEConv GNN\n-> Gated Fusion h_struct in R^128"]
    PHYS --> FILM["3B. Biophysical FiLM Layer\nAffine (γ, β) + Autoxidation Shift + Hill Gate\n-> Modulated State z_i(t) in R^128"]
    ENC --> FILM
    FILM --> POOL["3C. Competitive GPCR Mixture Pooling\n4-Head Self-Attention + Occupancy Softmax\n-> z_formula(t) in R^128"]
    POOL --> MAN["3D. Hyperspherical Bottleneck\nMLP + CenteringNorm + L2 Norm\n-> z_manifold(t) in S^63"]

    MAN --> ZCA["4A. Global ZCA Whitening\nW_zca in R^(64x64) -> z_white(t) in S^63"]
    S --> ODT["4B. Two-Stage Odor Threshold QSAR\nStage A Activity Clf + Stage B 4-Model Ensemble\n-> ODT & OAV(t)"]
    S1 --> ODT

    ZCA --> PSYCH["4C. Calibrated Mixture Psychophysics\nStevens Power Law + Cosine Masking\n-> Effective Perceptual Vector"]
    ODT --> PSYCH
    ZCA --> SEM["4D. Multi-Scale Semantic Classifier (ensemble_v6)\n785-D Fused Input -> 3-Bagged MLP + Per-Label Heads\n-> 16 Coarse, 129 Fine, 60 Specialist Notes"]
    PSYCH --> CONF["4E. Prototype Tagger & Split Conformal Calibration\nR^182 Space + Optional w_user -> 90% Confidence Sets"]
    SEM --> CONF
```

---

## 1. Quantum Electronic Super-Ensemble (3D/2D Neural Models)

Predicts quantum-mechanical electronic reactivity features (`ΔE_DFT` HOMO–LUMO gap, `E_HOMO`, `E_LUMO`, dipole moment `μ`) from 3D conformers and semi-empirical xTB inputs, feeding downstream chemical survival and Stage 2 conditioning.

- **Cross-Modality 4-Checkpoint Ensemble:** Combines two structurally distinct neural families (2 random seeds each: `42`, `777`):
  - **Family A — `GF-PaiNN-v2` (SO(3)-Equivariant 3D Message Passing):**
    - Uses 3D interatomic distances with `CosineCutoff` (`5.0 Å`) and 50-basis `RadialBasisRBF`.
    - Coupled scalar–vector message passing (`GFPaiNNMessage` + `GFPaiNNUpdate`) preserving 3D rotational equivariance.
    - Readout via `FrontierOrbitalAttentionPool` (logit-clipped attention over atomic frontier-orbital contributions).
  - **Family B — `Q-GraphGPS` (2D + 3D Quantum-Electrostatic Graph Transformer):**
    - Local track: `CovalentGINETrack` (bond-conditioned graph isomorphism message passing).
    - Global track: 8-head `QuantumBiasedGlobalAttention` biased by 16-basis `LongRangeGaussianRBF` (`0.5–14.0 Å`).
    - Readout via `StarkOrbitalAttentionPool` (4-D Stark electrostatic features + clipped orbital attention).
- **Blending & Uncertainty:** Precision-weighted 4-model blend with cross-modality disagreement and **Mondrian conformal calibration** (`90%` coverage guarantee on unseen scaffolds; `0.1274 eV` test MAE on `N = 32,165` held-out molecules).

---

## 2. Multi-Task Thermodynamic Property Predictor (Chained Tree Ensembles)

Predicts 6 physicochemical properties from `SMILES` required for evaporation and substrate partitioning: normal boiling point (`bp_celsius`), melting point (`mp_celsius`), vapor pressure (`log_vp_mmHg`), Abraham H-bond acidity/basicity (`abraham_A`, `abraham_B`), and octanol–air partition (`log_koa`).

- **Per-Target Model Family:** 5-fold **Bemis-Murcko scaffold-grouped** ensemble combining:
  - `HistGradientBoostingRegressor` (multiple L1 `absolute_error` and L2 `squared_error` depth/regularization configs)
  - `ExtraTreesRegressor`
  - Non-negative simplex ensemble weights optimized via `L-BFGS-B` on **out-of-fold** scaffold-CV predictions to minimize MAE.
- **Physics-Informed Chained Stacking (Zero Leakage):**
  1. `bp_celsius` and `mp_celsius` ensembles are trained first, generating strictly out-of-fold predictions $\hat{T}_b$ and $\hat{T}_m$.
  2. Two analytical priors are computed from those out-of-fold predictions and appended as input features to the `log_vp_mmHg` ensemble:
     - **Clausius–Clapeyron / Trouton prior** from $\hat{T}_b$
     - **Prausnitz–Yalkowsky solid-fugacity prior** from $\hat{T}_m$: $\Delta \log_{10} P = -0.0099 \cdot \max(0, \hat{T}_m - 25^\circ\text{C})$
- **Local Uncertainty Head:** A secondary `HistGradientBoostingRegressor` (`loss="absolute_error"`) is trained on out-of-fold absolute residuals $|y - \hat{y}_{\text{OOF}}|$ to output per-molecule standard error $\hat{\sigma}$.
- **Applicability-Domain Guard:** Flags carbon-free inorganic fluids outside the organic QSPR training distribution.

---

## 3. Neural Sensory Manifold Encoder (Stage 2)

Maps any single molecule or multi-component mixture at time $t$ into a **coordinate-free 64-D unit-hypersphere representation** $z_{\text{manifold}}(t) \in \mathbb{S}^{63}$ that captures receptor activation, concentration gating, and mixture interactions.

### 3A. Hybrid Molecular Structural Backbone (`h_struct ∈ ℝ¹²⁸`)
Fuses global physicochemical/fingerprint descriptors with a learned molecular graph network:
- **Tabular Branch (`729 → 256 → 128`):**
  - Inputs: `217` continuous RDKit descriptors (compressed with $\text{sign}(x)\cdot\log(1+|x|)$ to tame extreme topological indices) + `512-bit` Morgan ECFP4 (`radius=2`).
  - **Stochastic Bit-Block Dropout (`p = 0.50` during training):** Randomly drops the entire 512-bit fingerprint block half the time, forcing the encoder to rely on scaffold-invariant continuous descriptors and the GNN rather than memorizing fingerprints.
  - Projection: `BatchNorm1d → Linear(729, 256) → SiLU → Dropout(0.10) → Linear(256, 128) → LayerNorm`.
- **Graph Branch (`MolecularGraphBackbone`, `GINEConv`):**
  - Node features (`45-D`): one-hot atomic number, degree, formal charge, hybridization, H-count, aromaticity, ring membership, chirality, scaled mass & valence.
  - Edge features (`12-D`): bond type, conjugation, ring membership, bond stereochemistry.
  - **4 residual `GINEConv` layers** (`hidden_dim = 128`, `LayerNorm`, `SiLU`, `Dropout(0.10)`), followed by concatenated `global_mean_pool + global_max_pool` (`256 → 128`).
- **Gated Fusion:**
  $$g = \sigma\!\big(W_g [h_{\text{tab}} \parallel h_{\text{gnn}}]\big), \qquad h_{\text{struct}} = \text{LayerNorm}\!\big(g \odot h_{\text{gnn}} + (1 - g) \odot h_{\text{tab}}\big) \in \mathbb{R}^{128}$$

### 3B. Biophysical FiLM Modulation (`z_i(t) ∈ ℝ¹²⁸`)
Conditions $h_{\text{struct}}$ on the 9-D biophysical state vector $b_i(t) = [\log_{10} C_{\text{air}}, \log_{10} C_{\text{mucus}}, m_{\text{surf}}, \Delta E_{\text{DFT}}, E_{\text{HOMO}}, \mu, A+B, \log K_{OA}, M_{\text{ox}}]$:
- **Affine Conditioning:** `MLP(9 → 128 → 256)` produces $(\gamma, \beta)$ for residual FiLM scaling $(1 + \gamma) \odot h_{\text{struct}} + \beta$.
- **Autoxidation Perturbation:** Dedicated linear projection `ox_proj(M_ox)` shifts latent channels when oxidized byproducts accumulate.
- **Physiological Hill Concentration Gate:** Learnable threshold $c_{\text{ODT}}$ (init `-8.0`) and slope $k_{\text{Hill}}$ (init `1.5`) attenuate silent molecules toward zero:
  $$z_i(t) = \text{LayerNorm}\!\big((1+\gamma)\odot h_{\text{struct}} + \beta + W_{\text{ox}} M_{\text{ox}}\big) \cdot \sigma\!\left(\frac{\log_{10} C_{\text{mucus}, i}(t) - c_{\text{ODT}}}{|k_{\text{Hill}}|}\right)$$

### 3C. Competitive GPCR Mixture Pooling (`z_formula(t) ∈ ℝ¹²⁸`)
Aggregates $N$ active components $\{z_1(t), \dots, z_N(t)\}$ into one mixture vector:
1. **Cross-Component Interaction:** 4-head `MultiheadAttention` across formula components with residual `LayerNorm` to model synergy and cross-masking.
2. **Competitive Occupancy Weights:** Learned intrinsic affinity head (`128 → 64 → 1`) combined with mucosal concentration and learnable temperature $\tau \in [0.1, 5.0]$:
   $$\alpha_i(t) = \text{softmax}_i\!\left(\frac{\log_{10} C_{\text{mucus}, i}(t) + a(z_i)}{\tau}\right)$$
3. **Variance-Preserving Aggregation:** Normalizes by $\sqrt{\sum_i \alpha_i^2}$ so multi-component blends do not suffer variance collapse relative to single molecules.

### 3D. Hyperspherical Bottleneck & Multi-Task Training Heads
- **Bottleneck (`128 → 128 → 64`):** `Linear → SiLU → Linear → HypersphericalCenteringNorm` (population running mean/variance centering) → $L_2$ normalization onto $\mathbb{S}^{63}$.
- **Multi-Task Training Objectives** (backbone frozen after training):
  1. **Human OR Bioassay Head (`BilinearGPCRHead`, rank 32):** Low-rank bilinear ligand–receptor pocket inner product (`64 → 96 → 32` ligand projection × `num_receptors × 32` pocket embeddings), trained with **Weighted Focal Masked BCE Loss** (`γ = 2.0`) to handle ~2.3% positive sparsity.
  2. **Cosine-Linear Semantic Head on $\mathbb{S}^{63}$:** Learnable temperature scale (clamped $\le 32$), trained with **Asymmetric Multi-Label Loss** (`γ_neg = 4.0`, `γ_pos = 0.0`, `clip = 0.05`).
  3. **Contrastive / Metric Head (`64 → 64 → 64`):** Trained with **Continuous Mixture Loss** (Smooth L1 + MSE) on human mixture similarity pairs.
  4. **Hyperspherical Uniformity Loss** (Wang & Isola, `t = 2.0`): Prevents cone collapse and enforces isotropic spread on $\mathbb{S}^{63}$.

---

## 4. Perceptual Potency, Semantics & Conformal Calibration (Stage 3)

Decouples the frozen 64-D biological manifold from human threshold gating, semantic vocabulary classification, and calibrated uncertainty sets.

### 4A. Global ZCA Whitening
- Fits covariance whitening matrix $W_{\text{ZCA}} \in \mathbb{R}^{64 \times 64}$ (`ε = 1e-4`) strictly on Stage 2 training molecules (zero benchmark leakage), mapping $z_{\text{manifold}} \mapsto z_{\text{white}} = \text{normalize}((z - \mu) W_{\text{ZCA}}) \in \mathbb{S}^{63}$.

### 4B. Two-Stage Odor Detection Threshold (ODT) QSAR
- **Input Features (`286-D`):** `16` RDKit physicochemical descriptors + `14` olfactory SMARTS functional-group counts (aldehydes, lactones, thiols, pyrazines, etc.) + `256-bit` Morgan ECFP4 + Stage 1 thermodynamic properties (`log VP`, `log Koa`, `A`, `B`).
- **Stage A (Activity Gate):** Binary classifier (`odor_clf`) separating odor-active vs. odorless molecules (`5-fold` scaffold-CV).
- **Stage B (Potency Regressor):** Simplex-weighted 4-model ensemble (**ElasticNet/Ridge + HistGradientBoosting + ExtraTrees + RandomForest**) linearly calibrated (`slope`, `intercept`) into mucosal biophase units (`log10 C_mucus`), yielding per-component Odor Activity Values $\text{OAV}_i(t) = 10^{\log_{10} C_{\text{mucus}, i}(t) - \text{ODT}_i}$.

### 4C. Calibrated Mixture Psychophysics
- 7-parameter biophysical blending model optimized via `L-BFGS-B` on Snitz 2013 + Ravia 2020 (strictly prior-free):
  - **MW-dependent Stevens power-law exponents** (`stevens_base = 0.4158`, `stevens_steric = 0.3486`, `s_half_base = 1200.0`)
  - **Cosine-similarity receptor masking matrix** (`mask_base = 0.2118`, `mask_cos = 0.7756`, `mask_floor = 0.2917`)
  - **Holistic vs. pooled blend weight** (`w_mix = 0.0503`) fusing Stage 2's holistic mixture vector $z_{\text{mix, white}}$ with OAV-weighted component vectors.

### 4D. Multi-Scale Perfumery Semantic Classifier (`ensemble_v6`)
- **Input (`785-D`):** Standardized concatenation of $z_{\text{white}} \in \mathbb{R}^{64}$ and extended structural / SMARTS / fingerprint features (`721-D`).
- **Architecture:** Trained on **6,107 unique molecules** (5,191 train / 916 scaffold-disjoint validation):
  - **3-Bagged Multi-Task MLP** (`LayerNorm + GELU` hidden blocks) predicting joint coarse & fine descriptor logits.
  - Blended with per-label linear/tree heads across a **two-tier taxonomy**: **16 coarse families**, **2 malodor flags**, **129 fine descriptors**, and **60 specialist sub-notes**.
- **Single-Molecule Residual Readout (`105-D`, for public neat-odorant benchmarks):**
  $$F_{\text{readout}} = \big[\, z_{\text{white}} \in \mathbb{R}^{64} \;\parallel\; b_i(t) \in \mathbb{R}^{9} \;\parallel\; \text{PCA}_{32}(x_{\text{struct}}) \in \mathbb{R}^{32} \,\big]$$

### 4E. Few-Shot Prototype Tagger & Split Conformal Calibration
- **Prototype Space (`ℝ¹⁸²`):** Concatenates whitened manifold coordinates with learned semantic probability features, enabling zero-retraining registration of custom user tags from 3–5 exemplar molecules.
- **Personal Sensitivity Vector:** Optional element-wise receptor weighting $w_{\text{user}} \in \mathbb{R}^{64}$ for individual perceptual profiles.
- **Split Conformal Prediction (`α = 0.10`, 90% target coverage):** Computes standardized margin non-conformity scores $s = -z_{\text{score}}$ against the isotropic background distribution and outputs calibrated confidence sets $\{y : s(x, y) \le \hat{q}_{1-\alpha}\}$.

---

## Summary of Trainable ML Models in Production

| Module | Model Family | Input → Output | Primary Role |
| :--- | :--- | :--- | :--- |
| **Quantum Super-Ensemble** | `GF-PaiNN-v2` (×2) + `Q-GraphGPS` (×2) | 3D conformer + xTB → `ΔE_DFT, E_HOMO, E_LUMO, μ` | Electronic reactivity & stability |
| **Escape Property Predictor** | 6 chained `HGB + ExtraTrees` ensembles + error heads | SMILES → `Tb, Tm, log VP, A, B, log Koa` + `σ` | Volatility & substrate partitioning |
| **Structural Backbone** | `729-D` Tabular MLP + 4-layer `GINEConv` GNN | SMILES + Graph → `h_struct ∈ ℝ¹²⁸` | Scaffold-generalizable molecular encoding |
| **Sensory Manifold** | FiLM + 4-head Attention Pooling + `S⁶³` Bottleneck | `h_struct` + `b_i(t)` → `z_manifold ∈ S⁶³` | Concentration- & mixture-aware biology |
| **ODT QSAR** | Activity Classifier + `Ridge/HGB/ET/RF` ensemble | `286-D` struct/phys → odor flag + `log10 ODT` | Silence vs. suprathreshold potency |
| **Semantic Classifier (`v6`)** | 3-Bagged `LN+GELU` MLP + per-label heads | `785-D` fused → 16 coarse / 129 fine / 60 specialist | Human-readable olfactory vocabulary |
| **Conformal & Psychophysics** | ZCA + L-BFGS-B Stevens/Masking + Split Conformal | `S⁶³` + OAV → calibrated `90%` note sets | Mixture perception & uncertainty sets |
