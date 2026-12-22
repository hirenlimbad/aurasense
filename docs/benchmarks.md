# AuraSense Canonical Benchmark Summary

A single, **deduplicated** record of the **20 distinct, latest, and most rigorous benchmarks** run on AuraSense (freshly re-run and verified on **December 20, 2026** against the current codebase). Every entry covers a unique capability—older versions, overlapping subsets, and engineering smoke tests have been removed (see [Excluded & Superseded Benchmarks](#excluded--superseded-benchmarks) at the bottom).

> **Evaluation Standard:** Where available, **strict zero-lookup ML mode** (`use_empirical_refs=False`, `use_empirical_odt_table=False`) and **held-out / scaffold-disjoint / stimulus-disjoint** results are reported rather than older or easier numbers, regardless of score.

---

## Quick Index

| # | Benchmark | Domain | Primary Headline Result |
| ---: | :--- | :--- | :--- |
| 1 | Suite 1 — Notes-Based Perfume Accuracy | End-to-End | **91.4%** Broad / **71.4%** Top-1 All-3 (Strict ML) |
| 2 | Suite 3 v2.1 — Dual-Layer Crossover Phase | End-to-End | **15/15** phys laws · **96%** flip/overlap · **56%** `t_50` in-band |
| 3 | Suite 7 — Dynamic Temperature Modes | End-to-End | **100%** Top-1 · **35/35** C/Py parity (**8.8×**) |
| 4 | Suite 4 — Conformal Fairness & Personalization | Fairness | **91.73%** personalized cov · `+5.26%` shared excess |
| 5 | Suite 2 — Scaffold-CV, Mayhew & TGSC | Stage 1 Physics | VP `R² = 0.841` · `t_OAV<1` **`ρ = 0.978`** |
| 6 | 4-Paper Pure Organic Vapor Pressure | Stage 1 ML | **`R² = 0.887`** · `ρ = 0.969` · MAE `0.295` |
| 7 | ASTM D3539-87 Filter Paper (`t_90%`) | Blotter Physics | **`ρ = 0.976`** · shifted `R² = 0.882` · `1.38×` med. err |
| 8 | Spaska et al. (2024) Flux Scaling | Flux Scaling | Blotter `R² = 0.998` · Glass `R² = 0.986` |
| 9 | Teixeira et al. (2012) Fig. 2.13 UNIFAC | Mixture Thermo | **`r = 0.9715`** (vs. textbook `0.958`) |
| 10 | Saiyasombati & Kasting (2003) Skin Mix | Skin Mixture | Fixative **`9/11` (82%)** · Vec B MAE `0.160` |
| 11 | Deacon et al. (2024) Dermal IVPT | Skin / Uptake | Vehicle **`r = 0.833`** (beats PBPK-E `0.807`) |
| 12 | Kasting, Miller & Nitsche Wind & Dose | Skin Airflow | Large **`R² = +0.842`** · Dose **`6/6` (100%)** |
| 13 | Suite 5 — Mayhew 2022 Odor/Odorless | Stage 3 Filter | **`0.9576` AUC** · **99.1%** TNR · 89.7% acc |
| 14 | Stage 3 ODT 5-Fold Scaffold-CV | Stage 3 ODT | Stage A BalAcc **85.4%** · Stage B `ρ = 0.768` |
| 15 | GoodScents / Leffingwell Descriptors | Perception | Macro AUROC **`0.8382`** · Micro **`0.8984`** |
| 16 | DREAM / Keller et al. (2016) | Perception | Pleasantness **`r = 0.5656`** · All-21 `r = 0.1329` |
| 17 | Snitz et al. (2013) Mixture Similarity | Mixtures (CV) | 5-fold stimulus-disjoint CV **`r = 0.6062`** |
| 18 | Ravia et al. (*Nature* 2020) Metamers | Mixtures (CV) | 5-fold stimulus-disjoint CV **`r = 0.5137`** |
| 19 | Olfactorian 281-Formula Stress Test | Real-World | **281/281** crash-free · **87.7% / 96.2%** accords |
| 20 | Olfactorian Pyramid & Dosage Audit | Real-World | Blotter `ρ = 0.687` · `0/128` base too fast |

---

## 1. End-to-End Pipeline & Dynamic System

### 1. Suite 1 — Notes-Based Perfume Accuracy (`bench1.json`, `N = 35`)
- **Why:** Verifies full-pipeline Top / Heart / Base note and phase-duration accuracy across 15–42 °C using non-overlapping interior phase windows (no `any()` pooling), separating Strict ML from Production Overrides.
- **Source:** [benchmark_results_suite1_suite3.md](full_benchmarking/benchmark_results_suite1_suite3.md)

| Mode & Criterion | Top | Heart | Base | All 3 Correct | Mean Duration Acc |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Strict ML — Broad Conformal** | 100.0% | 94.3% | 91.4% | **91.4% (32/35)** | **95.2%** |
| **Strict ML — Top-1 Single Scent** | 91.4% | 85.7% | 80.0% | **71.4% (25/35)** | **85.7%** |
| **Strict ML — Precise Fine/Specialist** | 65.7% | 54.3% | 54.3% | **20.0% (7/35)** | **58.1%** |
| Production — Broad Conformal | 100.0% | 94.3% | 91.4% | 91.4% (32/35) | 94.5% |
| Production — Top-1 Single Scent | 82.9% | 85.7% | 74.3% | 62.9% (22/35) | 81.9% |
| Production — Precise Fine/Specialist | 62.9% | 57.1% | 54.3% | 20.0% (7/35) | 58.3% |

### 2. Suite 3 v2.1 — Dual-Layer Crossover Phase (`bench3_v2.json`, `N = 54`)
- **Why:** Separates **Layer 1 (Physics)** from **Layer 2 (Perception)** when testing dominance transitions (`A → B`), ordered `T → H → B` pyramids, comparative physics laws (ratio, temperature, solvent, fixative trapping), and negative controls on a dense 26-point log grid.
- **Source:** [benchmark_results_suite3_v2.md](full_benchmarking/benchmark_results_suite3_v2.md)

| Tier & Metric | Strict ML Physics | Strict ML Perception | Prod Physics | Prod Perception |
| :--- | ---: | ---: | ---: | ---: |
| **Tier 1 (`N=25`):** Rank `ρ(t_50, TGSC_A)` | **0.7498** | 0.4612 | **0.7521** | 0.5762 |
| **Tier 1 (`N=25`):** Flip / Phase Overlap (`~1 dec`) | 88.0% / 52.0% | **96.0% / 96.0%** | 88.0% / 52.0% | **96.0% / 96.0%** |
| **Tier 1 (`N=25`):** Midpoint `t_50` in Band | 32.0% (8/25) | **56.0% (14/25)** | 32.0% (8/25) | **60.0% (15/25)** |
| **Tier 2 (`N=8`):** Full Ordered Pyramid (`T→H→B`) | 75.0% (6/8) | 75.0% (6/8) | 75.0% (6/8) | **87.5% (7/8)** |
| **Tier 3 (`N=15`):** Comparative Physics Laws | **100.0% (15/15)** | **100.0% (15/15)** | **100.0% (15/15)** | **100.0% (15/15)** |
| **Tier 4 (`N=6`):** Negative Controls | 66.7% (4/6) | **100.0% (6/6)** | **100.0% (6/6)** | **100.0% (6/6)** |

### 3. Suite 7 — Dynamic Temperature Modes & Interpolation (`bench7.json`, `N = 35`)
- **Why:** Stress-tests non-isothermal schedules (`default`, `constant`, `ramp`, multi-point `keyframes`, step jumps), C-vs-Python parity, discretization convergence, thermodynamic sandwich bounds, path dependence, NIST Antoine ramp error, and runtime latency.
- **Source:** [benchmark_results_suite7.md](full_benchmarking/benchmark_results_suite7.md)

| Metric | Result |
| :--- | ---: |
| Validity / Checkpoints (`≤0.05 °C`) / Invalid Rejections | **35/35** · **35/35** · **8/8** |
| Mass Conservation & C-vs-Python Parity (`<1e-9`) | **35/35** (`Δm = 9.99e-16`, `Δf = 3.46e-14`) |
| Isolated `ΔT` Chunk / Combined Convergence | **6/6** · **6/6** (`<3%` mass, `<0.10` log10 flux) |
| Mass / Crossover Sandwich Bounds | **27/27** · **6/6** |
| Flux Legs / Warming Depl. / Cooling Pres. / Path Dep. | 25/26 · **7/7** · **4/4** · **2/2** |
| Top-1 Single-Scent & Broad Conformal (Strict ML & Hybrid) | **68/68 (100.0%)** |
| Latency: C `_ode_fast.so` vs. Python Fallback | **56.73 ms** vs. 496.75 ms (**8.8× speedup**) |
| NIST Antoine Ramp MAE (`15↔45 °C` / `-5→65 °C`) | **0.033** / **0.071** `log10 mmHg` |

### 4. Suite 4 — Conformal Fairness & Personalization (`55` subjects, `473` molecules)
- **Why:** Evaluates conformal calibration, sharpness, and demographic fairness on real human observers (Keller 2016 / DREAM) against a hypergeometric random-set baseline, using SMILES-grouped splits and zero test-label oracle for specific anosmia.
- **Source:** [benchmark_results_suite4.md](full_benchmarking/benchmark_results_suite4.md)

| Metric | Value |
| :--- | ---: |
| Shared 17-Tag `western_perfumer`: Cov / `\|C(X)\|` / Random / **Excess** | 25.14% / `1.77/17` / 19.88% / **`+5.26%`** |
| Shared 6-Tag `dream_consensus_panel`: Cov / `\|C(X)\|` / Random / **Excess** | 47.94% / `2.34/6` / 38.95% / **`+9.00%`** |
| Personalized 50/50 SMILES Split (6-Tag): Cov / `\|C(X)\|` / Random / **Excess** | **91.73%** / `5.33/6` / 88.8% / **`+2.90%`** |
| Consensus Alignment Bias (`ρ`) | `-0.0470` (`western`) / `-0.0758` (`dream`) |
| Zero-Oracle Specific Anosmia FP Rate (`131` trials) | 88.5% (`dream`) / **97.7%** (`western` & fitted `w_user`) |

---

## 2. Evaporation Physics & Thermodynamics

### 5. Suite 2 — Scaffold-CV, Unseen Mayhew & TGSC Persistence (`bench2.json`)
- **Why:** Tests zero-leakage VP/BP generalization across unseen chemical scaffolds (`N = 3,396`, 605 Bemis-Murcko groups) and unseen Mayhew 2022 organics (`N = 7`), plus sensory persistence (`t_OAV<1`) vs. TGSC longevity ratings (`N = 25` odorants).
- **Source:** [benchmark_results_suite2.md](full_benchmarking/benchmark_results_suite2.md)

| Sub-Test | N | Result |
| :--- | ---: | ---: |
| 5-Fold Scaffold-CV `log10 VP` (MAE / `R²` / `ρ`) | 3,396 | `0.644` / **0.8414** / **0.9364** |
| 5-Fold Scaffold-CV `BP °C` (MAE / `R²`) | 3,396 | `21.15 °C` / **0.8563** |
| Unseen Mayhew 2022 VP MAE (`ρ`) / BP MAE (`ρ`) | 7 | **0.422** (`0.8929`) / `19.05 °C` (`0.7500`) |
| Odorants Mass Half-Life `t_50` (`ρ` / log `r`) | 25 | **0.9656** / **0.9605** |
| Odorants Sensory Persistence `t_OAV<1` (`ρ` / log `r`) | 25 | **0.9778** / **0.9477** |
| Odorants Fragrance Tier (`<12h / 12–96h / >96h`) | 25 | **80.0% (20/25)** |

### 6. Pure Organic Vapor Pressure — 4 Literature Papers Combined (`N = 36`, Strict ML)
- **Why:** Validates pure-component vapor pressure predictions against tabulated experimental measurements across Kasting 2003, Deacon 2024 (including crystalline solids), Kasting Chapter, and Ingram 2021.
- **Latest Result (Post-`itr3` Retrain):** `log10` MAE = **`0.295`**, RMSE = **`0.442`**, **`R² = 0.887`**, Spearman **`ρ = 0.969`** *(up from pre-fix MAE `0.410`, `R² = 0.656`, `ρ = 0.902`)*.
- **Notable Verification:** Balk & Ford (1999) OECD TG 104 confirmed real `Tonalide` VP is `0.0682 Pa` (correcting a 1,000× textbook typo); strict ML predicts `0.0166 Pa` (`4.1×`).

### 7. ASTM D3539-87 Filter Paper Evaporation (`N = 61` Real Solvents)
- **Why:** Anchors blotter/paper-strip evaporation kinetics (`t_90%`) against standardized filter-paper measurements spanning `40 s` to `91 h`.
- **Latest Result (Dec 20, all 61):** raw **`R² = 0.8596`**, shifted **`R² = 0.8820`**, Pearson **`r = 0.9757`**, Spearman **`ρ = 0.9758`**, median fold error **`1.38×`**, slope **`1.210`** (`77.0%` within 2×, `86.9%` within 3×, `95.1%` within 5×).

### 8. Spaska et al. (2024) Steady-State Evaporation Flux Scaling (9 Decades)
- **Why:** Tests physical flux scaling law accuracy across 9 orders of magnitude (from *p,p'*-DDT to pentane/acetone) on both filter paper (`blotter`) and windless beaker (`glass`).
- **Latest Result (Post-`itr3`):**
  - **Blotter vs. ASTM (`N = 10`):** shifted **`R² = 0.998`**, slope = **`1.007`**.
  - **Glass 293 K windless (`N = 5`):** raw **`R² = 0.986`**, `log10` MAE = **`0.178`**.

### 9. Teixeira et al. (2012) Fig. 2.13 Quaternary UNIFAC (`N = 9`)
- **Why:** Only direct ground-truth validation of non-ideal mixture activity coefficients (`γ_i`, e.g., ethanol boosting limonene headspace 4.5–5.8×) on real lab GC perfume mixtures.
- **Result:** AuraSense UNIFAC **`r = 0.9715`** (slightly beats Teixeira's own textbook UNIFAC `r = 0.958`; 100% preserved after all physics fixes).

### 10. Saiyasombati & Kasting (2003) Human Skin 12-Component Fragrance Mixture
- **Why:** Only benchmark validating multi-component **in-vivo human skin** evaporation (`Vec A` 11-comp vs. `Vec B` 12-comp with 15-pentadecanolide musk fixative).
- **Latest Result (Dec 20):**
  - **Vec B (8.3% musk, 7.25 h):** MAE = **`0.1607`** (−39% vs. `0.261`), `r = 0.6809`, `ρ = 0.7273`, `R² = -0.0093` (up from `-1.080`).
  - **Vec A (24 h):** MAE = **`0.189`**, `r = 0.738`, `ρ = 0.791`.
  - **Musk Fixative Direction (`Δf < 0`):** **`9/11 (82%)`** (up from `5/11` sign inversion).

### 11. Deacon et al. (2024) 24h In-Vitro Dermal Mass Loss (`IVPT`, 6 CosEU Chemicals)
- **Why:** Tests competition between evaporation and dermal absorption against experimental Cosmetics Europe 24 h IVPT data and compares directly to Deacon's published **PBPK-E** model (`r = 0.807`, `ρ = 0.600`).
- **Latest Result (Dec 20):**
  - **5% Vehicle:** **`r = 0.8329`**, **`ρ = 0.6957`**, MAE `24.9%` *(beats PBPK-E's `r = 0.8072`, `ρ = 0.6000` on these 6 chemicals)*.
  - **Neat:** MAE `22.1%`, `r = 0.7499`, `ρ = 0.6377` (up from `29.0%`, `r = 0.423`).

### 12. Kasting, Miller & Nitsche — Skin Wind Speed & Dose Scaling (`Fig. 5`)
- **Why:** Validates physical airflow velocity scaling and sub-saturation dose regime (`Large dose > Small dose` evaporated fraction) for benzyl alcohol on skin at 32 °C.
- **Latest Result (Post-`itr3`):** Large-dose **`R² = +0.842`** (`ρ = 1.000`), Small-dose **`R² = +0.111`** (up from `-3.84`), Dose ordering **`6/6 (100%)`**.

---

## 3. Odor Activity, Perception & Human Mixtures

### 13. Suite 5 — Non-Odorant vs. Odorant Screening (Unseen Mayhew 2022, `N = 234`)
- **Why:** Proves the system filters out odorless organic molecules (128 odor / 106 odorless) strictly outside training data with zero `EMPIRICAL_ODT_TABLE` lookups.
- **Source:** [benchmark_results_suite5.md](full_benchmarking/benchmark_results_suite5.md)

| Mode | ROC-AUC | PR-AUC | Accuracy | Balanced Acc | Non-Odorant TNR | Odorant TPR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Strict ML (no rules, no table)** | **0.9576** | 0.9726 | **89.7% (210/234)** | **90.5%** | **99.1% (105/106)** | 82.0% (105/128) |
| Hybrid (rules + QSAR, no table) | **0.9592** | 0.9742 | **89.7% (210/234)** | **90.5%** | **99.1% (105/106)** | 82.0% (105/128) |

### 14. Stage 3 ODT 5-Fold Bemis-Murcko Scaffold-CV
- **Why:** Evaluates quantitative odor detection threshold potency regression (Stage B)—not covered by any binary benchmark—alongside Stage A odor-activity classification on unseen scaffolds.
- **Latest Result (Step 3):**
  - **Stage A (`N = 1,899`):** BalAcc **`0.8535`** (`+4.71 pts`), ROC-AUC **`0.9415`**.
  - **Stage B (`N = 292`):** `R²` = **`0.6320`**, MAE = **`0.7411`**, Spearman **`ρ = 0.7675`**.

### 15. GoodScents / Leffingwell Multi-Label Descriptors (`N = 599`, `74` descriptors)
- **Why:** Standard public multi-label benchmark measuring odor-descriptor ranking quality vs. a Morgan+RF baseline.
- **Source:** [public_benchmarks_report.json](benchmarks/results/public_benchmarks_report.json)
- **Result:** Macro AUROC = **`0.8382`** (vs. Morgan+RF `0.7974`), Micro AUROC = **`0.8984`** (vs. `0.8733`).

### 16. DREAM / Keller et al. (2016) Continuous Perception (`N = 416`, `21` descriptors)
- **Why:** Measures continuous human pleasantness and perceptual-descriptor intensity prediction against Morgan+RF and published DREAM benchmarks.
- **Source:** [public_benchmarks_report.json](benchmarks/results/public_benchmarks_report.json)
- **Result:** Pleasantness `r =` **`0.5656`** (vs. Morgan+RF `0.5262`; Keller population `0.71`, individual `0.41`); Salient-10 `r = 0.2430`; All-21 mean `r = 0.1329`, MAE = `8.89`, AUROC = `0.5785`.

### 17. Snitz et al. (2013) Human Mixture Similarity (5-Fold Stimulus-Disjoint CV)
- **Why:** Validates predicted perceptual similarity on real human pairwise ratings of multi-component odor mixtures without stimulus leakage.
- **Latest Result (Step 4 CV):** 5-fold stimulus-disjoint CV **`r = 0.6062`** (up from `0.6018`).

### 18. Ravia et al. (*Nature* 2020) Olfactory Metamers (5-Fold Stimulus-Disjoint CV)
- **Why:** Hardest mixture perception test—whether chemically disjoint mixtures that smell alike to humans are predicted as similar without stimulus leakage.
- **Latest Result (Step 4 CV):** 5-fold stimulus-disjoint CV **`r = 0.5137`** (up from `0.4681`; fitted `r = 0.592`).

---

## 4. Real-World Perfumer Formula Audits

### 19. Olfactorian 281-Formula Stress Test & Human-Title Accords
- **Why:** Stress-tests the full UI pipeline (`Stage 1 → 2 → 3 → grouping`) on messy real-world `~18`-ingredient formulas and evaluates non-circular accord recognition strictly against human perfumers' formula titles.
- **Source:** [olfactorian_benchmark_report.md](olfactory_data_extracted/olfactorian_benchmark_report.md)

| Metric / Subset | N | Skin `32 °C` | Blotter `22 °C` |
| :--- | ---: | ---: | ---: |
| Titled Formulas (Top-1 / Broad) | 199 | **80.9% / 93.0%** | 81.9% / 92.0% |
| Named Accords (Top-1 / Broad) | 106 | **87.7% / 96.2%** | 87.7% / 95.3% |
| 100% Pure-Chemical Titled (Top-1 / Broad) | 65 | **92.3% / 96.9%** | 90.8% / 95.4% |
| Crash-Free / OAV Explosions (`>1e6`) | 281 | **281/281 (100%)** / **0** | **281/281 (100%)** / **0** |
| Skin Faster Than Blotter / Trace Hijacks / `at 24h` Edge | 281 | **93.6%** / 1.8% / **0.0% (0/281)** | — |

### 20. Olfactorian Volatility Pyramid & ODT Dosage Audit
- **Why:** Cross-checks Stage 1 evaporation physics against real perfumers' consensus Top / Middle / Base tiers (`N = 423`) and Stage 3 ODTs against median real-world dosage (`N = 409`).
- **Source:** [odt_volatility_audit_report.md](olfactory_data_extracted/odt_volatility_audit_report.md)
- **Result:**
  - **Stage 1 vs. Pyramid (`N = 423`):** `ρ =` **`0.6868`** (blotter `t_50`), `0.6773` (`-log10 VP`), `0.6472` (skin `t_50`). Median blotter `t_50`: **`2.7h` (Top) → `65.1h` (Heart) → `272.1h` (Base)**; skin `t_50`: **`0.4h → 3.4h → 6.6h`**. **`0 / 128`** base notes predicted too fast.
  - **Stage 3 ODT vs. Dosage (`N = 409`):** Strict ML `ρ = 0.2266` (`r = 0.1103`); Prod `ρ = 0.2465` (`r = 0.1776`); `0/409` flagged `≥ 4.0` odorless *(surfaced ~7 under-potent outliers such as `Evernyl` `+1.76` and `Okoumal` `+1.07`)*.

---

## Excluded & Superseded Benchmarks

| Excluded Item | Reason Removed (Deduplicated / Superseded By) |
| :--- | :--- |
| Suite 3 v1 (`bench3.json`, `N = 40`) | Superseded by **#2 Suite 3 v2.1** (dual-layer physics vs. perception protocol). |
| Suite 6 (`15–45 °C` constant sweep) | Superseded by **#3 Suite 7** (covers constant sweeps, NIST Antoine, ramps, keyframes, parity). |
| Suite 5 Curated 40 diagnostic | Smaller non-external subset; superseded by **#13 Mayhew 2022 (`N = 234` unseen)**. |
| Suite 2 Non-Odorants (`N = 15`) | Redundant with **#13 Mayhew 2022 (`N = 234` unseen)**. |
| Deacon 2024 VP (`N = 21`) standalone | Already included inside **#6 4-Paper VP (`N = 36`)**. |
| Snitz (`r = 0.7037`) & Ravia (`r = 0.6819`) Nov 15 runs | Higher raw scores, superseded by stricter Dec 5 5-fold stimulus-disjoint CV (**#17, #18**). |
| Teixeira Tables 3.4–3.5 qualitative flash-off | Pre-fix qualitative check; superseded quantitatively by **#2 Suite 3 v2.1** & **#7 ASTM D3539**. |
| `verify_stage1.py` & `test_temp_interpolation.py` | Internal engineering regression checks; covered by **#3 Suite 7** & **#5 Suite 2**. |
