# Full Benchmarking Suite: Before vs. After 5 Physics & ML Fixes

- **Pre-fix baseline backup:** `full_benchmarking/baseline_pre_fixes/` (all 7 original `.md` reports + all 10 `.json` files preserved intact)
- **Post-fix reports:** `full_benchmarking/benchmark_results_suite*.md` (re-run 2026-12-05 on updated `v3_stage1` physics + retrained multi-task VP/BP/MP predictor)
- **Note on Suite 4 (`eval_suite4_conformal_fairness.py`):** Evaluates Stage 2 + Stage 3 only on fixed `log10_c_mucus = -4.0` (zero Stage 1 calls, ~45 min runtime), so its metrics are strictly unchanged.

---

## Side-by-Side Scorecard Across All 7 Suites

### Suite 1 — Notes-Based Perfume Accuracy (`bench1.json`, N = 35)

| Criterion | Before | After | Delta |
| :--- | :---: | :---: | :---: |
| **Production** — Top-1 Single Scent (All 3 Correct) | 57.1% (20/35) | **71.4% (25/35)** | **+14.3 pts** |
| **Production** — Top-1 Mean Phase Duration Acc | 78.9% | **84.4%** | **+5.5 pts** |
| **Production** — Broad Conformal (All 3 Correct) | 88.6% (31/35) | **91.4% (32/35)** | **+2.8 pts** |
| **Strict ML** — Precise Fine/Specialist (All 3 Correct) | 11.4% (4/35) | **17.1% (6/35)** | **+5.7 pts** |
| **Strict ML** — Broad Conformal (All 3 Correct) | 94.3% (33/35) | 91.4% (32/35) | -2.9 pts (-1 case @ 15°C) |
| **Strict ML** — Top-1 Single Scent (All 3 Correct) | 65.7% (23/35) | 62.9% (22/35) | -2.8 pts (-1 case) |

---

### Suite 2 — Evaporation Accuracy (Scaffold-CV, Unseen Mayhew 2022 & Real TGSC)

| Metric | Before | After | Delta |
| :--- | :---: | :---: | :---: |
| **External Unseen Mayhew 2022 VP MAE** (N=7) | 0.555 | **0.453** | **-18.4% err** |
| **External Unseen Mayhew 2022 BP MAE** (N=7) | 17.63 °C | 19.05 °C | +1.42 °C |
| **Odorants (N=25) Sensory Persistence $t_{\text{OAV}<1}$ $\rho$** | 0.8248 | **0.9732** | **+0.1484** |
| **Odorants (N=25) Sensory Log-Scale Pearson $r$** | 0.7812 | **0.9425** | **+0.1613** |
| **Odorants (N=25) Mass Half-Life Log-Pearson $r$** | 0.9430 | **0.9597** | **+0.0167** |
| **Odorants (N=25) Like-for-Like Tier Accuracy** | 68.0% (17/25) | **76.0% (19/25)** | **+8.0 pts** |
| **Non-Odorants (N=15) 24h Evap Range Accuracy** | 93.3% (14/15) | **100.0% (15/15)** | **+6.7 pts (Perfect)** |

---

### Suite 3 v1 — Rigid-Window Crossover Detection (`bench3.json`, N = 40)

| Metric | Before | After | Delta |
| :--- | :---: | :---: | :---: |
| **Controls (N=6) Stability Pass** (Strict ML / Production) | 50.0% / 83.3% | **66.7% / 100.0%** | **+16.7 / +16.7 pts** |
| **Actual Crossovers (N=34) Audible Flip** (Strict ML / Prod) | 73.5% / 73.5% | 58.8% / 61.8% | -14.7 / -11.7 pts |
| **Actual Crossovers (N=34) In-Window Timing** | 23.5% (8/34) | 17.6% (6/34) | -5.9 pts |
| **Median Timing Error** (Strict ML) | 3.55h / 0.51 dec | 4.07h / 0.65 dec | +0.52h |

---

### Suite 3 v2.1 — Upgraded Dual-Layer Crossover Suite (`bench3_v2.json`, N = 54)

| Tier & Metric | Before | After | Delta |
| :--- | :---: | :---: | :---: |
| **Tier 3 Comparative Physics Laws (N=15)** — Strict ML Perception | 12/15 (80.0%) | **15/15 (100.0%)** | **+20.0 pts (All 4 cols 100%)** |
| **Tier 4 Negative Controls (N=6)** — Strict ML Phys / Prod Phys / Prod Perc | 5/6 · 4/6 · 5/6 | **6/6 · 6/6 · 6/6** | **All 4 cols 100%** |
| **Tier 1 (N=25) Production Perception Rank $\rho$** | 0.2098 (p=0.33) | **0.5639 (p=0.0041)** | **+0.3541** |
| **Tier 1 (N=25) Perception Phase Overlap** (Strict ML / Prod) | 24/25 / 24/25 | **24/25 / 24/25** | Unchanged (96%) |
| **Tier 1 (N=25) Strict ML Physics Rank $\rho$** | 0.8339 | 0.7761 | -0.0578 |
| **Tier 2 Pyramids (N=8)** — Physics Ordered / Perception Ordered (Strict ML) | 6/8 / 8/8 | 6/8 / 6/8 | 0 / -2 (skin Vanillin cases) |

---

### Suite 4 — Conformal Fairness (DREAM 55 Humans)

- **Unchanged (Stage 2/3 only, zero Stage 1 calls):** 17-tag excess coverage `+6.14%`, 6-tag excess coverage `+9.63%`, personalized 50/50 SMILES-split coverage `91.73%`.

---

### Suite 5 — Non-Odorant vs. Odorant Identification (Unseen Mayhew 2022 Lab Data, N = 234)

| Metric | Before | After | Delta |
| :--- | :---: | :---: | :---: |
| **Mayhew 2022 (N=234) Strict ML ROC-AUC** | 0.9500 | **0.9592** | **+0.0092** |
| **Mayhew 2022 (N=234) Hybrid ROC-AUC** | 0.9556 | **0.9645** | **+0.0089** |
| **Mayhew 2022 (N=234) Overall Accuracy** | 86.3% (202/234) | **90.2% (211/234)** | **+3.9 pts (+9 mols)** |
| **Mayhew 2022 (N=234) Balanced Accuracy** | 87.3% | **90.9%** | **+3.6 pts** |
| **Mayhew 2022 (N=234) Odorant Recall (TPR)** | 77.3% (99/128) | **83.6% (107/128)** | **+6.3 pts** |
| **Mayhew 2022 (N=234) Non-Odorant TNR / F1** | 97.2% / 86.1% | **98.1% / 90.3%** | **+0.9 / +4.2 pts** |
| **Curated 40-Mol Diagnostic** — Hybrid / Strict ML QSAR | 40/40 · 33/40 | **40/40** · 31/40 | 0 · -2 |

---

### Suite 6 — Temperature Sensitivity (`15–45°C` Sweep on All 35 `bench1` + 34 `bench3`)

| Metric | Before | After | Delta |
| :--- | :---: | :---: | :---: |
| **Flux Increasing & Mass Decreasing (`15→45°C`)** | 5/5 & 5/5 | **5/5 & 5/5** | 100% |
| **NIST Antoine MAE (Water + Ethanol, 15–45°C)** | 0.193 | **0.038** | **5.1× better (Water guard + 3.9× Ethanol gain)** |
| **Crossover Strictly Accelerated (`15°C > 45°C`)** | 27/34 (79.4%) | 24/34 (70.6%) | -3 cases |
| **All-3 Broad Accuracy @ 15°C / 22°C** | 85.7% / 88.6% | **88.6% / 91.4%** | **+2.9 / +2.8 pts** |
| **All-3 Broad Accuracy @ 32°C / 37°C / 45°C** | 94.3% / 94.3% / 94.3% | 88.6% / 88.6% / 85.7% | -5.7 to -8.6 pts |

---

### Suite 7 — Dynamic Temperature Interpolation & Multi-Keyframe Suite (`bench7.json`, N = 35)

| Metric | Before | After | Delta |
| :--- | :---: | :---: | :---: |
| **Top-1 Single-Scent Accuracy (Strict ML)** | 66/68 (97.1%) | **68/68 (100.0%)** | **+2.9 pts (Perfect)** |
| **Top-1 Hybrid / Broad Hybrid / Broad Strict ML** | 68/68 each | **68/68 each (100%)** | Perfect |
| **C vs. Python Parity (`< 1e-9`) & Speedup** | 35/35 (`8.7×`) | **35/35 (`9.1×`)** | Exact (`Δm=1.8e-15`) |
| **NIST Antoine Ramp MAE — Ethanol (`15↔45°C` / `-5→65°C`)** | 0.152 / 0.148 | **0.039 / 0.087** | **3.9× better!** |
| **NIST Antoine Ramp MAE — Water (`15↔45°C` / `-5→65°C`)** | 0.234 / 0.246 | **0.024 / 0.054** | **9.7× / 4.6× better (inorganic Water guard)** |
| **NIST Antoine Combined MAE (`15↔45°C` / `-5→65°C`)** | 0.193 / 0.197 | **0.032 / 0.071** | **6.1× / 2.8× better!** |
| **Isolated `ΔT` Chunk / Combined Convergence** | 6/6 / 6/6 | **6/6** / 5/6 | `case_09` `3.93%` vs `3%` tol |
| **Dynamic Flux Legs (`up`/`down`)** | 26/26 | 25/26 | `case_11` skin volatile depleted by 8h |
| **Thermodynamic Sandwich & Path-Dependence** | 27/27 · 6/6 · 2/2 | **27/27 · 6/6 · 2/2** | 100% preserved |
