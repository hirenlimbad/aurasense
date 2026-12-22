# AuraSense Benchmark Report: Suite 4 (Conformal Validity & Multi-Human Fairness — Leakage-Free)

- **Runtime:** 2691.39s (CPU, Keller et al. 2016 / DREAM real human cohort)
- **Subjects Evaluated:** 55 real human observers | **Unique Molecules:** 473
- **Protocol Fixes Applied:** Evaluates coverage AND sharpness $|C(X)|$ on the **same model**, reports exact **Hypergeometric Random-Set Baseline** & **Excess Coverage**, splits personalized conformal & anosmia strictly by **unique SMILES** (zero molecule leakage), and **eliminates the test-label oracle** from Specific Anosmia.

## 1. Global Shared Model Fairness Across All 55 Subjects (Coverage + Sharpness + Random Baseline)

| Fairness Metric | 17-Tag `western_perfumer` (Primary Sharp Model) | 6-Tag `dream_consensus_panel` |
| :--- | ---: | ---: |
| **Mean Per-Subject Coverage** | **25.07%** | 48.23% |
| **Mean Set Size $|C(X)|$** | **1.67 / 17** | 2.32 / 6 |
| **Hypergeometric Random-Set Baseline** | 18.94% | 38.60% |
| **Excess Coverage (Actual − Random Baseline)** | **+6.14%** | **+9.63%** |
| **Std Dev Across Subjects** | 6.82% | 6.79% |
| **5th-Percentile Subject Coverage** | 15.33% | 37.19% |
| **Worst-Subject (Min) Coverage** | 12.95% | 33.82% |
| **Max–Min Disparity Gap** | 33.82% | 30.69% |
| **Subjects Meeting $\ge 90\%$ Target** | 0.0% | 0.0% |

## 2. Molecule-Grouped Personalized Split-Conformal Calibration (50/50 Split by Unique SMILES)

- **Subjects Evaluated:** 55
- **Mean Personalized Test Coverage:** **91.73%** (5th-pct: 84.52%, Min: 82.26%)
- **Mean Personalized Set Size $|C(X)|$:** **5.33 / 6 tags** (Random baseline: 88.8%, Excess coverage: **+2.90%**)

## 3. Majority/Consensus Bias & Leakage-Free Specific Anosmia Check

- **Consensus Alignment Bias (Spearman $\rho$ typicality vs. `western_perfumer` coverage):** `-0.1068`
- **Consensus Alignment Bias (Spearman $\rho$ typicality vs. `dream_consensus` coverage):** `-0.1109`
- **Held-Out Anosmic Trials (50/50 SMILES split, no test-label oracle):** 131
  - Shared `dream_consensus_panel` FP Rate: **114/131 (87.0%)**
  - Shared `western_perfumer` FP Rate: **128/131 (97.7%)**
  - Calibration-Fitted `w_user` (`western_perfumer`) FP Rate (no oracle): **128/131 (97.7%)**

## 4. Demographic Subgroup Parity (`western_perfumer` 17-Tag Model)

### Gender

| Group | N Subjects | Mean Coverage | Min Coverage | Mean $|C(X)|$ | Excess Coverage |
| :--- | ---: | ---: | ---: | ---: | ---: |
| F | 33 | 24.98% | 12.95% | 1.67 | +5.67% |
| M | 22 | 25.21% | 13.33% | 1.66 | +6.84% |

### Age Bracket

| Group | N Subjects | Mean Coverage | Min Coverage | Mean $|C(X)|$ | Excess Coverage |
| :--- | ---: | ---: | ---: | ---: | ---: |
| <=30 | 24 | 25.20% | 12.95% | 1.67 | +5.87% |
| 31-45 | 21 | 26.58% | 13.33% | 1.66 | +7.68% |
| >45 | 10 | 21.61% | 15.22% | 1.68 | +3.53% |

### Race

| Group | N Subjects | Mean Coverage | Min Coverage | Mean $|C(X)|$ | Excess Coverage |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Black | 25 | 23.44% | 13.33% | 1.65 | +5.46% |
| White | 17 | 26.32% | 12.95% | 1.70 | +6.04% |
| unknown | 6 | 24.39% | 17.43% | 1.66 | +5.86% |
| Asian | 5 | 27.30% | 22.18% | 1.69 | +8.46% |
| American Indian/Pacific Islander | 2 | 31.37% | 26.73% | 1.61 | +10.41% |

## 5. Lowest-Coverage Subjects (`western_perfumer` Worst-Case Audit)

| Subject ID | Gender | Age | Race | N Eval | 17-Tag Cov | 17-Tag $|C(X)|$ | Pers. Cov (6-Tag) | Typicality $\rho$ |
| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 27 | F | <=30 | White | 1498 | 13.0% | 1.59 | 86.5% | 0.355 |
| 6 | M | 31-45 | Black | 225 | 13.3% | 1.64 | 86.9% | 0.229 |
| 52 | F | >45 | Black | 46 | 15.2% | 1.46 | 82.6% | 0.134 |
| 18 | M | >45 | Black | 520 | 15.4% | 1.59 | 83.6% | 0.297 |
| 45 | M | >45 | White | 319 | 16.3% | 1.68 | 88.1% | 0.189 |
