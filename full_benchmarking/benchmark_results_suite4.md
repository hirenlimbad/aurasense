# AuraSense Benchmark Report: Suite 4 (Conformal Validity & Multi-Human Fairness — Leakage-Free)

- **Runtime:** 604.41s (CPU, Keller et al. 2016 / DREAM real human cohort)
- **Subjects Evaluated:** 55 real human observers | **Unique Molecules:** 473
- **Protocol Fixes Applied:** Evaluates coverage AND sharpness $|C(X)|$ on the **same model**, reports exact **Hypergeometric Random-Set Baseline** & **Excess Coverage**, splits personalized conformal & anosmia strictly by **unique SMILES** (zero molecule leakage), and **eliminates the test-label oracle** from Specific Anosmia.

## 1. Global Shared Model Fairness Across All 55 Subjects (Coverage + Sharpness + Random Baseline)

| Fairness Metric | 17-Tag `western_perfumer` (Primary Sharp Model) | 6-Tag `dream_consensus_panel` |
| :--- | ---: | ---: |
| **Mean Per-Subject Coverage** | **25.14%** | 47.94% |
| **Mean Set Size $|C(X)|$** | **1.77 / 17** | 2.34 / 6 |
| **Hypergeometric Random-Set Baseline** | 19.88% | 38.95% |
| **Excess Coverage (Actual − Random Baseline)** | **+5.26%** | **+9.00%** |
| **Std Dev Across Subjects** | 6.86% | 6.83% |
| **5th-Percentile Subject Coverage** | 14.82% | 37.01% |
| **Worst-Subject (Min) Coverage** | 10.87% | 32.60% |
| **Max–Min Disparity Gap** | 34.42% | 33.53% |
| **Subjects Meeting $\ge 90\%$ Target** | 0.0% | 0.0% |

## 2. Molecule-Grouped Personalized Split-Conformal Calibration (50/50 Split by Unique SMILES)

- **Subjects Evaluated:** 55
- **Mean Personalized Test Coverage:** **91.73%** (5th-pct: 84.52%, Min: 82.26%)
- **Mean Personalized Set Size $|C(X)|$:** **5.33 / 6 tags** (Random baseline: 88.8%, Excess coverage: **+2.90%**)

## 3. Majority/Consensus Bias & Leakage-Free Specific Anosmia Check

- **Consensus Alignment Bias (Spearman $\rho$ typicality vs. `western_perfumer` coverage):** `-0.0470`
- **Consensus Alignment Bias (Spearman $\rho$ typicality vs. `dream_consensus` coverage):** `-0.0758`
- **Held-Out Anosmic Trials (50/50 SMILES split, no test-label oracle):** 131
  - Shared `dream_consensus_panel` FP Rate: **116/131 (88.5%)**
  - Shared `western_perfumer` FP Rate: **128/131 (97.7%)**
  - Calibration-Fitted `w_user` (`western_perfumer`) FP Rate (no oracle): **128/131 (97.7%)**

## 4. Demographic Subgroup Parity (`western_perfumer` 17-Tag Model)

### Gender

| Group | N Subjects | Mean Coverage | Min Coverage | Mean $|C(X)|$ | Excess Coverage |
| :--- | ---: | ---: | ---: | ---: | ---: |
| F | 33 | 25.27% | 10.87% | 1.76 | +5.05% |
| M | 22 | 24.94% | 11.56% | 1.77 | +5.57% |

### Age Bracket

| Group | N Subjects | Mean Coverage | Min Coverage | Mean $|C(X)|$ | Excess Coverage |
| :--- | ---: | ---: | ---: | ---: | ---: |
| <=30 | 24 | 25.24% | 13.55% | 1.76 | +5.07% |
| 31-45 | 21 | 26.76% | 11.56% | 1.76 | +6.87% |
| >45 | 10 | 21.47% | 10.87% | 1.79 | +2.31% |

### Race

| Group | N Subjects | Mean Coverage | Min Coverage | Mean $|C(X)|$ | Excess Coverage |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Black | 25 | 23.40% | 10.87% | 1.75 | +4.44% |
| White | 17 | 26.53% | 13.55% | 1.80 | +5.24% |
| unknown | 6 | 24.81% | 18.81% | 1.74 | +5.46% |
| Asian | 5 | 26.87% | 22.97% | 1.80 | +6.97% |
| American Indian/Pacific Islander | 2 | 31.69% | 28.71% | 1.62 | +10.69% |

## 5. Lowest-Coverage Subjects (`western_perfumer` Worst-Case Audit)

| Subject ID | Gender | Age | Race | N Eval | 17-Tag Cov | 17-Tag $|C(X)|$ | Pers. Cov (6-Tag) | Typicality $\rho$ |
| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 52 | F | >45 | Black | 46 | 10.9% | 1.65 | 82.6% | 0.134 |
| 6 | M | 31-45 | Black | 225 | 11.6% | 1.78 | 86.9% | 0.229 |
| 27 | F | <=30 | White | 1498 | 13.6% | 1.69 | 86.5% | 0.355 |
| 45 | M | >45 | White | 319 | 15.4% | 1.80 | 88.1% | 0.189 |
| 18 | M | >45 | Black | 520 | 15.8% | 1.70 | 83.6% | 0.297 |
