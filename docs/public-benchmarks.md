# AuraSense: Benchmarks & Scientific Validation

## Why Multi-Layer Benchmarking Is Necessary

In conventional machine learning tasks such as image classification, ground truth is discrete and unambiguous, so a single accuracy score is enough. Olfactory simulation is fundamentally different for three reasons:

1. **Layer-Wise Architecture:** AuraSense models scent as a causal chain—liquid escape, mixture thermodynamics, environmental/skin transport, human threshold gating, and perceptual integration. A single combined score could hide compensating errors or lookup shortcuts. Each layer must therefore be tested independently under strict **pure machine learning** conditions (zero empirical lookup tables).
2. **Perceptual Subjectivity:** Smell has no single exact-word answer key. Descriptors like *"lemon,"* *"citrus,"* *"zesty,"* and *"fresh"* often describe the same percept, and sensitivity varies across people. Fair evaluation requires confidence sets, Top-1 picks, mixture similarity, and cross-subject tests together.
3. **Absence of In-House Wet-Lab Validation:** All benchmarks below compare against published experimental papers, public psychophysical datasets, and computational stress tests. **We have not yet performed in-house wet-lab trials** (such as GC–MS headspace measurements, gravimetric blotter runs, or blinded human sniffing panels). Until then, these results represent strong quantitative alignment with literature—not a replacement for physical lab testing.

---

## Quick Notation Guide

| Symbol | Plain-English Meaning | Ideal |
| :--- | :--- | :--- |
| **`ρ`** (Spearman) | **Ranking accuracy** — did we order fast vs. slow (or strong vs. weak) correctly? | `1.0` |
| **`r`** (Pearson) | **Linear trend** — do predicted and lab values rise and fall proportionally? | `1.0` |
| **`R²`** | **Magnitude fidelity** — how close are the actual values (not just the trend)? | `> 0.8` |
| **`MAE` / `×`** | **Typical error** — in `log10` decades (`0.30 ≈ 2×`) or fold error (`1.38×`). | `0` / `1.0×` |
| **`t_50` / `t_90%`** | Time for **50% / 90%** of a liquid's mass to evaporate. | Matches lab |
| **`t_OAV<1`** | **Sensory fade time** — when vapor drops below human detection threshold. | Matches longevity |
| **`γ_i`** | **Activity coefficient** — how a mixture boosts or suppresses a molecule's vapor. | Matches GC lab |
| **`AUC` / `TNR`** | **Separation / Silence rate** — separating odorants from odorless chemicals. | `1.0` / `100%` |

---

## Core Pipeline Benchmarks

### 1. Top, Heart, and Base Note Lifecycle Accuracy
Evaluates whether the full pipeline predicts the right scent families across a perfume's opening, core, and drydown—without lookup tables or memorized overrides.

- **Data Source:** **LLM-curated synthetic benchmark** — **35 multi-ingredient perfume formulations** modeled on classic fragrance archetypes (RDKit-verified SMILES) across five temperatures (`15`, `22`, `32`, `37`, and `42 °C`), with reference Top, Heart, and Base note labels.
- **Evaluation:** Sampled strictly inside non-overlapping phase windows; a phase passes only if the prediction matches across **≥ 50%** of its interior time points (Pure ML mode).

| Strictness Level (`N = 35`, Pure ML) | Top | Heart | Base | All 3 Correct | Mean Duration Acc |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Broad Family (Confidence Set)** | **100.0%** | **94.3%** | **91.4%** | **91.4%** (32/35) | **95.2%** |
| **Top-1 Single Scent Pick** | **91.4%** | **85.7%** | **80.0%** | **71.4%** (25/35) | **85.7%** |
| **Exact Fine / Specialist Sub-Note** | 65.7% | 54.3% | 54.3% | 20.0% (7/35) | 58.1% |

**Takeaway:** Broad and Top-1 lifecycle tracking are reliable (**91.4%** / **71.4%** all-three; **100%** broad at skin temperatures `32–37 °C`), while hitting all three exact specialist sub-notes simultaneously remains hard (**20.0%**).

---

### 2. Note Crossover & Transition Dynamics
Tests whether the system detects when one note fades below another (`A → B`), preserves `Top → Heart → Base` ordering, and obeys physical causality laws.

- **Data Source:** **LLM-curated synthetic suite** anchored on canonical perfumery volatility references (TGSC longevity tiers, Mata/Teixeira archetypes) — **54 test cases**: 25 pairwise transitions, 8 three-note pyramids, 15 comparative physics-law tests (ratio, temperature, solvent, fixative trapping), and 6 negative controls.
- **Evaluation:** Evaluated on a dense 26-point log timeline separating **Layer 1 (Physics)** from **Layer 2 (Perception)** in Pure ML mode.

| Test Tier | Pure ML Physics | Pure ML Perception |
| :--- | ---: | ---: |
| **Pairwise Crossovers (`N = 25`):** Flip Rate / Band Overlap | 88.0% / 52.0% | **96.0%** / **96.0%** |
| **Pairwise Crossovers (`N = 25`):** Midpoint `t_50` in Band / Rank `ρ` | 32.0% / **0.750** | **56.0%** / 0.461 |
| **Ordered 3-Note Pyramids (`N = 8`, `T → H → B`)** | 75.0% (6/8) | 75.0% (6/8) *(87.5% rule-assisted)* |
| **Comparative Physics Laws (`N = 15`)** | **100.0%** (15/15) | **100.0%** (15/15) |
| **Negative Controls (`N = 6`)** | 66.7% (4/6) | **100.0%** (6/6) |

**Takeaway:** All **15/15** comparative physical laws and **6/6** perceptual controls pass, with **96%** pairwise flip/overlap detection (`median band error = 0.0`).

---

### 3. Blotter & Vapor Evaporation Kinetics
Validates pure-component evaporation timing and flux scaling against standardized laboratory measurements across nine orders of magnitude.

- **Data Source (Peer-Reviewed / Standardized Literature):**
  - **ASTM D3539-87 (Table A4.1):** **61 real volatile solvents** transcribed directly from the standard's filter-paper `t_90%` measurements (`40 s` to `91 h`).
  - **Spaska et al. (*ACS Omega*, 2024):** Published steady-state evaporation fluxes spanning 9 decades (from *p,p'*-DDT to pentane/acetone) on filter paper and windless glass.
- **Evaluation:** Pure ML vapor pressures fed directly into the ODE evaporation solver (zero lookup tables).

| Lab Benchmark | Key Metrics | Result |
| :--- | :--- | :--- |
| **ASTM D3539 Filter Paper (`N = 61`)** | `ρ` / `r` / Shifted `R²` (Raw `R²`) / Median Error | **`0.976`** / **`0.976`** / **`0.882`** (`0.860`) / **`1.38×`** (`95.1%` within `5×`) |
| **Spaska 2024 Blotter Flux (9 Decades)** | Shifted `R²` / Log-Log Slope | **`0.998`** / **`1.007`** (ideal `1.00`) |
| **Spaska 2024 Glass 293 K (Windless)** | Raw `R²` / `log10` MAE | **`0.986`** / **`0.178`** |

**Takeaway:** Blotter and glass evaporation physics closely match standardized laboratory curves (**`1.38×`** median error across 61 solvents; near-unity flux slope `1.007`).

---

### 4. Mixture Thermodynamics & Human Skin Evaporation
Tests non-ideal liquid interactions (UNIFAC), fixative trapping, and evaporation-vs-dermal-absorption competition on human skin.

- **Data Source (Peer-Reviewed Experimental Literature — Tables & Digitized Figures):**
  - **Teixeira et al. (2012, Fig. 2.13):** Published lab GC headspace activity coefficients (`γ_i`) for 3 quaternary hydroalcoholic perfume mixtures (`N = 9`).
  - **Deacon et al. (*Pharm. Res.*, 2024, Fig. 3):** Cosmetics Europe 24 h in-vitro skin mass loss (`N = 6`), benchmarked against the paper's dedicated **PBPK-E** model.
  - **Saiyasombati & Kasting (*IJCS*, 2003, Table I & Figs. 2–4):** Published in-vivo human forearm evaporation of a 12-component fragrance mixture with and without a musk fixative.
- **Evaluation:** Direct comparison against digitized experimental lab curves and tables in Pure ML mode.

| Literature Benchmark | Key Metrics | Result |
| :--- | :--- | :--- |
| **Teixeira 2012 Quaternary UNIFAC (`N = 9`)** | Activity coefficient `γ_i` Pearson `r` | **`0.972`** *(slightly beats textbook UNIFAC `0.958`)* |
| **Deacon 2024 Skin IVPT (`N = 6`, 5% Vehicle)** | Pearson `r` / Spearman `ρ` | **`0.833`** / **`0.696`** *(beats paper PBPK-E `0.807` / `0.600`)* |
| **Saiyasombati & Kasting 2003 Skin (`N = 12`)** | Fixative slowing sign / Vec B MAE (`r`, `ρ`) | **`9/11` (82%)** / **`0.161`** (`r = 0.681`, `ρ = 0.727`, `R² = -0.009`) |

**Takeaway:** Non-ideal mixture thermodynamics (`r = 0.972`) and directional skin/fixative trends (`82%` fixative sign, `r = 0.833` IVPT) align well with literature; exact absolute skin-evaporation magnitudes remain an active frontier (`R² ≈ 0` on Kasting Vec B).

---

### 5. Odorant vs. Odorless Filtering
Ensures the system does not hallucinate scents for odorless organic molecules (carriers, lipids, polar solids).

- **Data Source (Published Public Scientific Dataset):** **Mayhew et al. (*PNAS*, 2022)** — **234 strictly unseen organic molecules** (128 odorants, 106 odorless) filtered to be completely disjoint from all training sets.
- **Evaluation:** Full-trajectory peak Odor Activity Value (`max OAV >= 1.0`) in Pure ML mode with zero threshold lookup tables.

| Mode (`N = 234` Unseen Organics) | ROC-AUC | PR-AUC | Accuracy | Balanced Acc | Odorless Specificity (`TNR`) | Odorant Recall (`TPR`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pure ML (Zero Rules, Zero Tables)** | **0.958** | **0.973** | **89.7%** (210/234) | **90.5%** | **99.1%** (105/106) | 82.0% (105/128) |

**Takeaway:** **99.1%** of unseen odorless molecules are correctly kept silent, with strong overall separation (**`0.958` AUC**); the conservative threshold occasionally under-calls weak odorants (`82.0%` recall).

---

### 6. Dynamic Temperature & Real-World Formula Stress Test
Verifies numerical stability under changing temperature schedules and stress-tests the full system on messy, real-world perfumer formulas.

- **Data Source:**
  - **Dynamic Temperature Suite:** **LLM-curated synthetic schedules** (**35** non-isothermal cases: constant, ramps, multi-point keyframes, step jumps, path-dependence controls) paired with **NIST WebBook Antoine** experimental vapor-pressure curves.
  - **Real-World Formula Corpus:** **Web-scraped public perfumer database** (650 community formulas scraped from Olfactorian; **281** formulas with `≥90%` pure-chemical coverage, `~18` ingredients each), with chemical SMILES resolved via the **PubChem REST API** and validated with RDKit. Evaluated strictly against human perfumers' formula titles.
- **Evaluation:** Checks C-vs-Python numerical parity, thermodynamic bounds, runtime stability, and non-circular accord recognition on both skin (`32 °C`) and blotter (`22 °C`).

| Stress Test | Key Checks & Results |
| :--- | :--- |
| **Dynamic Temperature (`N = 35`)** | **`35/35`** C/Python parity (`Δm < 1e-15`, **`8.8×` speedup**) · **`27/27`** mass & **`6/6`** crossover sandwich bounds · **`68/68` (100%)** Top-1 scent · NIST ramp MAE **`0.033`** (`15↔45 °C`) |
| **Real-World Formulas (`N = 281`)** | **`281/281` (100%)** crash-free · **`0`** OAV explosions · **`0` (0.0%)** zero-width tail phases · **`93.6%`** skin faster than blotter · `1.8%` trace hijacks |
| **Title Accord Recognition (Skin `32 °C`)** | All Titled (`N=199`): **`80.9%`** Top-1 / **`93.0%`** Broad · Named Accords (`N=106`): **`87.7%` / `96.2%`** · 100% Pure-Chemical (`N=65`): **`92.3%` / `96.9%`** |

**Takeaway:** The engine runs reliably at production speed (`8.8×` C speedup, machine-precision parity) and generalizes cleanly to complex ~18-ingredient real-world formulas without crashes or runaway values.

---

## Supporting Benchmarks

### 7. Pure Organic Vapor Pressure Across Literature (`N = 36`)
Validates pure-component vapor pressure predictions across diverse liquid fragrances, cosmetic ingredients, and crystalline solids without empirical lookup tables.

- **Data Source (Peer-Reviewed Experimental Literature):** **36 experimental vapor-pressure entries** transcribed from **Saiyasombati & Kasting (2003, Table I)**, **Deacon et al. (2024, Table I)**, **Kasting et al. (Table 6)**, and **Ingram et al. (2021)**, cross-checked against OECD TG 104 musk measurements in **Balk & Ford (1999)**.
- **Evaluation:** Pure ML vapor pressure predictions at `25 °C` (`log10 mmHg`) graded on MAE, RMSE, `R²`, rank correlation, and tolerance bands.

| Subset (`25 °C`, Pure ML) | N | `log10` MAE | RMSE | `R²` | Pearson `r` | Spearman `ρ` | Within `±0.5` / `±1.0` log |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All 4 Papers Combined** | 36 | **0.295** | **0.442** | **0.887** | **0.947** | **0.969** | **86.1%** / **94.4%** |
| **Cosmetics & Crystalline Solids (Deacon)** | 21 | **0.248** | **0.346** | **0.922** | **0.964** | **0.955** | **90.5%** / **95.2%** |
| **Strictly Out-of-Training Subset** | 4 | 0.534 | 0.554 | **0.875** | **0.996** | **1.000** | 50.0% / **100.0%** |

**Takeaway:** **94.4%** of predictions fall within one order of magnitude (`R² = 0.887`, `ρ = 0.969`), including crystalline solids after adding melting-point physics; unseen `Tonalide` (`0.0166 Pa`) lands within `4.1×` of the OECD TG 104 lab value (`0.0682 Pa`).

---

### 8. Unseen Chemical Scaffold Generalization & Sensory Longevity
Tests whether volatility models generalize to completely unseen molecular backbones and whether simulated sensory fade time (`t_OAV<1`) matches perfumer longevity tiers.

- **Data Source:**
  - **Scaffold Cross-Validation:** **3,396 organic molecules** (`605` unique Bemis-Murcko scaffolds) compiled from public physicochemical databases (**OPERA / EPI Suite**).
  - **External Unseen Test:** **7 strictly unseen organic molecules** from **Mayhew et al. (*PNAS*, 2022)**.
  - **Sensory Longevity:** **25 canonical odorants** with published **TGSC** blotter substantivity hours (`1.5 h` to `500 h`).
- **Evaluation:** Zero-leakage 5-fold scaffold-grouped CV (no shared molecular backbone between train and test), external unseen testing, and like-for-like tiering (`Top < 12h`, `Heart 12–96h`, `Base > 96h`) on blotter at `22 °C`.

| Sub-Benchmark (Pure ML) | N | Key Metrics | Result |
| :--- | ---: | :--- | ---: |
| **5-Fold Scaffold-CV — Vapor Pressure** | 3,396 | `log10` MAE / `R²` / Spearman `ρ` | `0.644` / **`0.841`** / **`0.936`** |
| **5-Fold Scaffold-CV — Boiling Point** | 3,396 | MAE / `R²` | `21.15 °C` / **`0.856`** |
| **External Unseen Organics (Mayhew 2022)** | 7 | VP `log10` MAE (`ρ`) / BP MAE (`ρ`) | **`0.422`** (`0.893`) / `19.05 °C` (`0.750`) |
| **Sensory Persistence (`t_OAV<1` vs. TGSC)** | 25 | Spearman `ρ` / Log Pearson `r` / Tier Acc | **`0.978`** / **`0.948`** / **`80.0%` (20/25)** |

**Takeaway:** Generalizes cleanly to unseen chemical scaffolds (`VP ρ = 0.936`, unseen Mayhew MAE `0.422`) and closely tracks real perfumer longevity (**`ρ = 0.978`**).

---

### 9. Human Skin Airflow Velocity & Dose Scaling
Verifies whether skin evaporation responds physically to changing wind speeds and distinguishes heavy vs. trace application doses.

- **Data Source (Peer-Reviewed Literature — Digitized Figure):** **Kasting, Miller & Nitsche (Fig. 5)** — experimental evaporated fraction of benzyl alcohol on human skin at `32 °C` across **6 airflow speeds** (`0.165` to `8.0 m/s`) at both large (`127 µg/cm²`) and trace (`0.9 µg/cm²`) doses.
- **Evaluation:** Pure ML skin simulation graded on wind monotonicity, `R²`, MAE, and `Large > Small` dose ordering across all 6 wind speeds.

| Regime (`32 °C` Skin, 6 Wind Speeds) | MAE | `R²` | Pearson `r` | Spearman `ρ` |
| :--- | ---: | ---: | ---: | ---: |
| **Large Dose (`127 µg/cm²`)** | **0.052** | **+0.842** | **0.988** | **1.000** |
| **Trace / Small Dose (`0.9 µg/cm²`)** | 0.115 | +0.111 | **0.981** | **1.000** |
| **Dose Direction (`Large > Small`) & Wind Monotonicity** | — | — | **`6/6` (100%)** | **100% Monotonic** |

**Takeaway:** Wind-speed scaling and dose ordering are **100%** physically faithful (`Large R² = +0.842`), with a mild `-0.115` downward bias on ultra-trace doses.

---

### 10. Odor Detection Threshold Generalization (5-Fold Scaffold-CV)
Tests whether the two-stage threshold model can predict both *whether* an unseen molecule has a smell and *how potent* it is (concentration needed for detection).

- **Data Source (Published Scientific Compilations):** Curated literature odor-activity and detection-threshold records compiled from **Leffingwell**, **van Gemert**, and **Mayhew et al. (2022)** (`1,899` odor-activity molecules; `292` quantitative threshold molecules).
- **Evaluation:** Strict 5-fold Bemis-Murcko scaffold-grouped cross-validation (no shared scaffolds between training and validation folds).

| Threshold Stage (5-Fold Scaffold-CV) | N | Key Metrics | Result |
| :--- | ---: | :--- | ---: |
| **Activity Classifier (Odor vs. Odorless)** | 1,899 | Balanced Accuracy / ROC-AUC | **`85.4%`** / **`0.942`** |
| **Potency Regressor (`log10` ODT)** | 292 | `R²` / `log10` MAE / Spearman `ρ` | **`0.632`** / `0.741` / **`0.768`** |

**Takeaway:** Strong unseen-scaffold separation (`0.942` AUC) and solid potency ranking (`ρ = 0.768`), though exact threshold magnitudes still carry `~0.74` decade typical error.

---

### 11. Multi-Label Odor Descriptor Prediction (`N = 599`)
Benchmarks single-molecule odor descriptor classification against a standard molecular-fingerprint Random Forest baseline.

- **Data Source (Public Perfumery Databases):** **599 molecules** across **74 active odor descriptors** (`≥10` positive examples each) from the **GoodScents / Leffingwell** public odor corpus.
- **Evaluation:** 5-fold cross-validation comparing AuraSense's learned sensory representation (`105-D`) against a Morgan fingerprint + Random Forest baseline.

| Model (`N = 599`, 74 Descriptors) | Macro AUROC | Micro AUROC |
| :--- | ---: | ---: |
| **AuraSense Representation** | **0.838** (`+0.041`) | **0.898** (`+0.025`) |
| Morgan Fingerprint + Random Forest Baseline | 0.797 | 0.873 |

**Takeaway:** Consistently outperforms the standard Morgan+RF cheminformatics baseline across both macro (`0.838`) and micro (`0.898`) AUROC.

---

### 12. Continuous Human Perceptual Ratings (`N = 416`)
Evaluates how well the model predicts continuous human ratings of odor pleasantness and 21 perceptual qualities on a 0–100 scale.

- **Data Source (Published Human Panel Dataset):** **Keller et al. (*Science*, 2017 / DREAM Olfaction Challenge)** — **416 unique molecules** rated by human subjects on pleasantness and 20 semantic descriptors.
- **Evaluation:** 5-fold cross-validation against Morgan+RF and published DREAM population/individual reference correlations.

| Metric (`N = 416`, 5-Fold CV) | AuraSense | Morgan+RF Baseline | DREAM Published Ref. |
| :--- | ---: | ---: | :--- |
| **Pleasantness (`r`)** | **0.566** | 0.526 | Pop. `0.71` / Indiv. `0.41` |
| **Top 10 Salient Descriptors (Mean `r`)** | **0.243** | 0.191 | — |
| **All 21 Descriptors (Mean `r` / MAE / AUROC)** | `0.133` / **8.89** / **0.579** | `0.121` / 9.10 / 0.572 | Pop. `0.55` / Indiv. `0.21` |

**Takeaway:** Beats Morgan+RF on every metric and reaches ~80% of published DREAM population performance on pleasantness (`0.566`), while continuous 21-scale intensity ratings remain a known gap (`r = 0.133`).

---

### 13. Human Odor Mixture Similarity (Snitz 2013)
Tests whether predicted perceptual similarity matches real human pairwise similarity ratings for multi-component odor blends.

- **Data Source (Published Human Mixture Dataset):** **Snitz et al. (*PLOS ONE*, 2013)** — **106 multi-component odor mixtures** (`360` human-rated mixture pairs).
- **Evaluation:** Strict **5-fold stimulus-disjoint cross-validation** (mixtures in the test fold are never seen during mixture-psychophysics fitting).

| Evaluation Protocol | Pearson `r` |
| :--- | ---: |
| **5-Fold Stimulus-Disjoint CV (Latest)** | **`0.606`** |

**Takeaway:** Captures human mixture similarity (`r = 0.606`) on completely held-out blends without stimulus leakage.

---

### 14. Chemically Disjoint Olfactory Metamers (Ravia 2020)
Evaluates the hardest mixture test in olfaction: recognizing when two blends with **zero shared molecules** still smell alike to humans.

- **Data Source (Published Human Mixture Dataset):** **Ravia et al. (*Nature*, 2020)** — **28 multi-component stimuli** (`195` human-rated pairs, including `79` chemically disjoint metamer pairs).
- **Evaluation:** Strict **5-fold stimulus-disjoint cross-validation** on the current Stage 1–3 pipeline.

| Evaluation Protocol | Pearson `r` |
| :--- | ---: |
| **5-Fold Stimulus-Disjoint CV (Latest)** | **`0.514`** *(fitted `r = 0.592`)* |

**Takeaway:** Generalizes meaningfully (`r = 0.514` unseen CV) even when comparing chemically non-overlapping mixtures.

---

### 15. Multi-Human Conformal Fairness & Personalization (`55` Observers)
Audits whether confidence sets remain fair across demographics, whether per-person calibration hits target coverage on unseen molecules, and whether specific anosmia (odor blindness) can be detected without peeking at test labels.

- **Data Source (Published Human Panel Dataset):** **Keller et al. (2016 / DREAM)** — **55 individual human observers** rating **473 unique molecules** (with gender, age, and race metadata).
- **Evaluation:** Compares actual coverage against an exact hypergeometric random-set baseline (**excess coverage**), splits per-user calibration `50/50` by **unique SMILES** (zero molecule leakage), and tests specific anosmia strictly **without a test-label oracle**.

| Fairness / Calibration Check (`55` Real Humans) | Coverage | Mean Set Size | Excess vs. Random | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Shared 17-Tag Model** | 25.1% | `1.77 / 17` | **`+5.26%`** | Consensus bias `ρ = -0.047` (low) |
| **Shared 6-Tag Consensus Model** | 47.9% | `2.34 / 6` | **`+9.00%`** | Consistent across gender/age/race |
| **Personalized Calibration (50/50 SMILES Split)** | **91.7%** | `5.33 / 6` | **`+2.90%`** | Meets `≥90%` target on unseen molecules |
| **Zero-Oracle Specific Anosmia (`131` trials)** | — | — | — | **97.7% FP rate** *(unsolved frontier)* |

**Takeaway:** Per-person conformal calibration achieves **91.7%** coverage on unseen molecules with low consensus bias (`ρ = -0.047`), but predicting individual-specific anosmia without an oracle remains unsolved (**97.7%** false positives).

---

### 16. Real-World Perfumery Chemical Volatility & Dosage Audit (`N = 719`)
Cross-checks single-molecule evaporation half-lives and predicted odor thresholds against real perfumers' consensus pyramid classifications and actual formula dosages.

- **Data Source (Web-Scraped Database + API):** **719 unique pure aroma chemicals** extracted from **650 web-scraped Olfactorian perfumer formulas**, resolved to canonical SMILES via the **PubChem REST API** and validated with RDKit (`423` with `≥70%` perfumer pyramid consensus; `409` appearing in `≥3` formulas for median dosage).
- **Evaluation:** Compares simulated blotter (`22 °C`) and skin (`32 °C`) `t_50` against perfumer Top / Middle / Base consensus, and predicted ODT against real-world median dosage.

| Audit Check | N | Key Metric | Result |
| :--- | ---: | :--- | ---: |
| **Evaporation `t_50` vs. Perfumer Pyramid** | 423 | Blotter `ρ` / Skin `ρ` / `-log10 VP` `ρ` | **`0.687`** / **`0.647`** / **`0.677`** |
| **Median Blotter `t_50` by Perfumer Tier** | 423 | Top → Middle → Base | **`2.7 h` → `65.1 h` → `272.1 h`** *(Skin: `0.4 → 3.4 → 6.6 h`)* |
| **Base Notes Predicted Too Fast (`<4 h`)** | 128 | Outlier count | **`0 / 128` (0.0%)** |
| **Predicted ODT vs. Median Formula Dosage** | 409 | Pure ML `ρ` / Prod `ρ` / False `≥4.0` Silenced | `0.227` / `0.247` / **`0 / 409`** *(~7 under-potent outliers e.g. Evernyl)* |

**Takeaway:** Stage 1 evaporation cleanly separates real perfumers' Top, Heart, and Base chemicals (**`2.7 h → 65.1 h → 272.1 h`**, zero base-note failures), while the dosage audit pinpointed ~7 specific aroma chemicals (such as *Evernyl*) whose predicted thresholds are currently too weak.

---

## Known Limitations (Honest Summary)
- **No in-house wet-lab trials yet** — all validation is literature- and dataset-based.
- **Fine specialist sub-notes** (`20.0%` all-three exact match) and **zero-oracle specific anosmia** (`97.7%` false-positive rate) remain open research problems.
- **Single-chemical SMILES scope** — natural essential oils and absolutes are not yet modeled natively without chemical decomposition.
