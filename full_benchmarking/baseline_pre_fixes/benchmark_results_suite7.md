# AuraSense Benchmark Report: Suite 7 (Full Environment Temperature Mode & Interpolation Suite)

- **Runtime:** 66.11s (CPU, All 35 `bench7.json` Cases across 9 Categories + 2 Path-Dependence Pairs + 1 Constant Sweep + 8 Invalid Rejections — Zero Cherry-Picking)
- **Scope Beyond Suite 6:** Benchmarks all temperature schedule modes (`default`, explicit `constant`, 2-point `ramp`, multi-point `keyframes`, minute-based inputs, unsorted keyframes, step discontinuities), scalar/minute equivalence, C-vs-Python parity, chunk/Euler convergence, thermodynamic sandwich bounds, equal-mean path dependence, dynamic grid capture, NIST Antoine ramp MAE, and honest Top-1 Single-Scent vs. Broad Conformal semantics.

## 1. Executive Scorecard

| Pillar | Metric | Result |
| :--- | :--- | ---: |
| 1. Validity & Schedule Math | Formula + SMILES Validity | **35/35** |
| 1. Validity & Schedule Math | Piecewise-Linear & Mode Checkpoint Accuracy (`<= 0.05 °C`) | **35/35** |
| 1. Validity & Schedule Math | Invalid Schedule Rejections (`ValueError`) | **8/8** |
| 2. Numerical Integrity | Mass Conservation & Monotonic Depletion | **35/35** |
| 2. Numerical Integrity | C `run_ode_segment` vs Python Parity (`< 1e-9`) | **35/35** (max `Δm=1.33e-15`, `Δf=2.12e-13`) |
| 3. Discretization Convergence | Isolated `ΔT` Chunking (`dt=10s`, `0.25°C` vs `0.05°C`) | **6/6** (`<1%` mass, `<0.02` log10 flux) |
| 3. Discretization Convergence | Combined Euler+Chunk (`dt=10s,0.25°C` vs `2s,0.05°C`) | **6/6** (`<3%` mass, `<0.10` log10 flux) |
| 4. Thermodynamic Bounds | Isothermal Sandwich `M(T_max) <= M(T(t)) <= M(T_min)` | **27/27** (strict interior `97/102`) |
| 4. Thermodynamic Bounds | Crossover Time Sandwich `t_c(T_max) <= t_c(T(t)) <= t_c(T_min)` | **6/6** |
| 5. Dynamic Phenomena | Warming Re-Bloom / Cooling / Reversible Flux Legs | **26/26** |
| 5. Dynamic Phenomena | Warming Depletion (`M_warm < M_cold`) & Cooling Preservation (`M_cool > M_hot`) | **7/7** & **4/4** |
| 5. Dynamic Phenomena | Paired Path-Dependence Controls (Equal 30°C Mean) | **2/2** |
| 5. Controls & Modes | Default / Constant / Flat Scalar Equivalence (`< 1e-10`) & Minute Parity | **8/8** & **✓** |
| 5. Controls & Modes | Constant-Temp Sweep (15/25/37/45°C Mono) & Non-Odorant Control | **✓** & **✓** |
| 6. Stage 2/3 Semantics | Dynamic Grid Validity / Critical Point Coverage (`norm <= 0.06`) | **26/26** / **87/87** (exact `<=0.05h`: `86/87`) |
| 6. Stage 2/3 Semantics | **Top-1 Single-Scent Accuracy** (Hybrid / Strict ML) | **68/68 (100.0%)** / **66/68 (97.1%)** |
| 6. Stage 2/3 Semantics | Broad Conformal Accuracy (Hybrid / Strict ML) | **68/68 (100.0%)** / **68/68 (100.0%)** |
| 7. Runtime Latency | C `run_ode_segment` vs Python Fallback Mean (Speedup) | **19.91 ms** vs **172.26 ms** (**8.7×**) |
| 8. External Ground Truth | NIST Antoine Ramp MAE (`15↔45°C` / `-5→65°C` extreme) | **0.193** / **0.197** log10 mmHg |

## 1b. Mode & Category Coverage (35 Cases across 9 Categories)

| Category | Cases | Temperature Modes | Substrates | `ΔT` Checkpoints | `C/Py` Parity |
| :--- | ---: | :--- | :--- | :---: | :---: |
| `warming_ramp` | 6 | `ramp` | blotter, glass, skin | 6/6 | 6/6 |
| `cooling_ramp` | 4 | `ramp` | blotter, skin | 4/4 | 4/4 |
| `multi_keyframe` | 5 | `keyframes` | blotter, skin | 5/5 | 5/5 |
| `path_dependence` | 4 | `ramp` | blotter, skin | 4/4 | 4/4 |
| `boundary_stress` | 4 | `ramp` | blotter, glass | 4/4 | 4/4 |
| `control` | 2 | `ramp` | blotter | 2/2 | 2/2 |
| `default_temp` | 3 | `default` | blotter, glass, skin | 3/3 | 3/3 |
| `constant_temp` | 4 | `constant` | blotter | 4/4 | 4/4 |
| `interpolation_formats` | 3 | `keyframes`, `ramp` | blotter | 3/3 | 3/3 |

## 2. ODE Discretization Convergence (Isolated `ΔT` Chunking & Combined `dt + ΔT`)

| Case | Category | `ΔT`-Only Max Mass Err | `ΔT`-Only `|Δ log10 Flux|` | Combined Max Mass Err | Combined `|Δ log10 Flux|` | Chunk | Comb |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| suite7_case_01 | warming_ramp | 0.007% | 0.0034 | 1.381% | 0.0191 | ✓ | ✓ |
| suite7_case_09 | cooling_ramp | 0.000% | 0.0041 | 2.566% | 0.0727 | ✓ | ✓ |
| suite7_case_11 | multi_keyframe | 0.007% | 0.0043 | 0.154% | 0.0101 | ✓ | ✓ |
| suite7_case_14 | multi_keyframe | 0.001% | 0.0039 | 0.996% | 0.0529 | ✓ | ✓ |
| suite7_case_20 | boundary_stress | 0.001% | 0.0032 | 0.138% | 0.0734 | ✓ | ✓ |
| suite7_case_22 | boundary_stress | 0.001% | 0.0043 | 0.067% | 0.0051 | ✓ | ✓ |

## 3. Crossover Timing Sandwich Under Dynamic Temperature

| Case | `T_min` | `T_max` | `t_cross(T_max)` | `t_cross(T(t))` | `t_cross(T_min)` | Pass |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| suite7_case_01 | 30.0°C | 40.0°C | 0.25h | 0.5h | 0.5h | ✓ |
| suite7_case_06 | 20.0°C | 45.0°C | 0.25h | 0.5h | 0.5h | ✓ |
| suite7_case_07 | 18.0°C | 40.0°C | 0.25h | 0.25h | 1.5h | ✓ |
| suite7_case_09 | 12.0°C | 45.0°C | 0.25h | 0.25h | 1.5h | ✓ |
| suite7_case_11 | 19.0°C | 36.0°C | 0.1h | 0.1667h | 0.5h | ✓ |
| suite7_case_20 | 25.0°C | 45.0°C | 1.05h | 3.0h | >4.0h | ✓ |

## 4. Paired Path-Dependence Controls (Identical Integral Mean Temperature = 30.0°C)

| Pair | Mean T (Early / Late) | Volatile Mass Early vs Late | `t_cross` (Early vs Late) | Late-Window Flux (Early vs Late) | Pass |
| :--- | :---: | :---: | :---: | :---: | :---: |
| pair_1_blotter | 30.0°C / 30.0°C | 0.0606 vs 0.8902 mg | 0.75h vs 1.5h | 0.0002 vs 0.0010 µg/s | ✓ |
| pair_2_skin | 30.0°C / 30.0°C | 0.2444 vs 1.0452 mg | 5.0h vs 9.0h | 0.0001 vs 0.0006 µg/s | ✓ |

## 5. Dynamic Thermal Flux & Bloom Legs

| Case | Window | Dir | Target | Flux `t_a` → `t_b` (µg/s) | Ratio | Pass |
| :--- | :--- | :---: | :--- | :--- | ---: | :---: |
| suite7_case_02 | 0.1667h → 2.0h | `up` | total | 0.00012 → 0.00059 | 4.79× | ✓ |
| suite7_case_03 | 0.5h → 1.5h | `up` | total | 0.01851 → 0.02678 | 1.45× | ✓ |
| suite7_case_04 | 0.5h → 3.0h | `up` | Vanillin | 0.00000 → 0.00005 | 12.50× | ✓ |
| suite7_case_07 | 0.25h → 2.0h | `down` | total | 0.59149 → 0.01938 | 0.03× | ✓ |
| suite7_case_08 | 0.5h → 4.0h | `down` | total | 0.04630 → 0.00600 | 0.13× | ✓ |
| suite7_case_09 | 0.1667h → 1.0h | `down` | total | 0.14229 → 0.00014 | 0.00× | ✓ |
| suite7_case_10 | 0.25h → 3.0h | `down` | total | 0.02411 → 0.00460 | 0.19× | ✓ |
| suite7_case_11 | 4.0h → 8.0h | `up` | total | 0.00650 → 0.01431 | 2.20× | ✓ |
| suite7_case_11 | 8.0h → 12.0h | `down` | total | 0.01431 → 0.00265 | 0.19× | ✓ |
| suite7_case_12 | 0.25h → 2.0h | `up` | total | 0.00099 → 0.00354 | 3.56× | ✓ |
| suite7_case_12 | 2.0h → 4.0h | `up` | total | 0.00354 → 0.01527 | 4.32× | ✓ |
| suite7_case_12 | 4.0h → 8.0h | `down` | total | 0.01527 → 0.00132 | 0.09× | ✓ |
| suite7_case_13 | 0.1h → 1.0h | `up` | total | 0.00009 → 0.00015 | 1.71× | ✓ |
| suite7_case_13 | 1.0h → 3.0h | `down` | total | 0.00015 → 0.00001 | 0.09× | ✓ |
| suite7_case_13 | 3.0h → 5.0h | `up` | total | 0.00001 → 0.00012 | 9.54× | ✓ |
| suite7_case_13 | 5.0h → 7.0h | `down` | total | 0.00012 → 0.00001 | 0.09× | ✓ |
| suite7_case_14 | 0.05h → 0.25h | `up` | Coumarin | 0.00013 → 0.00018 | 1.36× | ✓ |
| suite7_case_15 | 0.25h → 2.0h | `up` | Alpha-Santalol | 0.00006 → 0.00030 | 5.08× | ✓ |
| suite7_case_15 | 2.0h → 6.0h | `down` | total | 0.06783 → 0.00774 | 0.11× | ✓ |
| suite7_case_20 | 0.95h → 1.05h | `up` | total | 0.04807 → 0.10731 | 2.23× | ✓ |
| suite7_case_21 | 0.95h → 1.05h | `up` | total | 0.00575 → 0.01719 | 2.99× | ✓ |
| suite7_case_21 | 2.95h → 3.05h | `down` | total | 0.02200 → 0.00542 | 0.25× | ✓ |
| suite7_case_23 | 0.95h → 1.05h | `up` | total | 0.00566 → 0.01905 | 3.37× | ✓ |
| suite7_case_34 | 0.25h → 3.0h | `up` | Vanillin | 0.00002 → 0.00007 | 3.84× | ✓ |
| suite7_case_35 | 0.95h → 1.05h | `up` | total | 0.02633 → 0.13985 | 5.31× | ✓ |
| suite7_case_35 | 1.05h → 3.0h | `down` | total | 0.13985 → 0.03579 | 0.26× | ✓ |

## 6. Constant-Temperature Monotonicity Sweep & NIST Antoine Ramp Validation

**Explicit Constant Mode Monotonicity Sweep (15, 25, 37, 45C)** (Pass: `✓`)

| Case | Mode / Temp | 0h Flux (µg/s) | 2h Mass (mg) | `t_cross` (Lim→Lin) |
| :--- | ---: | ---: | ---: | ---: |
| suite7_case_29 | `15.0°C` | 1.2989 | 1.7667 | 0.75h |
| suite7_case_30 | `25.0°C` | 2.7311 | 1.5589 | 0.5h |
| suite7_case_31 | `37.0°C` | 6.1502 | 1.1142 | 0.25h |
| suite7_case_32 | `45.0°C` | 10.1100 | 0.8266 | 0.1h |

| Ramp Schedule | Molecule | Temp Span | MAE (`log10 mmHg`) | Max Err (`log10 mmHg`) | Samples |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `warming_15_to_45C` | Water | 15->45°C | 0.2344 | 0.3284 | 21 |
| `warming_15_to_45C` | Ethanol | 15->45°C | 0.1515 | 0.2159 | 21 |
| `cooling_45_to_15C` | Water | 45->15°C | 0.2344 | 0.3284 | 21 |
| `cooling_45_to_15C` | Ethanol | 45->15°C | 0.1515 | 0.2159 | 21 |
| `extreme_m5_to_65C` | Water | -5->65°C | 0.2463 | 0.4862 | 21 |
| `extreme_m5_to_65C` | Ethanol | -5->65°C | 0.1475 | 0.2833 | 21 |

## 7. Per-Case Summary (All 35 Cases)

| Case | Category | Mode | Sub | `ΔT_chk` | `C/Py` | Sandwich | Top-1 (Hyb/ML) / Broad (Hyb/ML) | C (ms) | Py (ms) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: |
| suite7_case_01 | warming_ramp | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 11.57 | 145.51 |
| suite7_case_02 | warming_ramp | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 17.68 | 196.65 |
| suite7_case_03 | warming_ramp | `ramp` | skin | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 8.49 | 132.54 |
| suite7_case_04 | warming_ramp | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 25.95 | 267.97 |
| suite7_case_05 | warming_ramp | `ramp` | skin | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 17.62 | 95.31 |
| suite7_case_06 | warming_ramp | `ramp` | glass | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 21.65 | 107.75 |
| suite7_case_07 | cooling_ramp | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 21.72 | 181.79 |
| suite7_case_08 | cooling_ramp | `ramp` | skin | ✓ | ✓ | ✓ | 2/2 (1) vs 2/2 (2) | 15.96 | 264.45 |
| suite7_case_09 | cooling_ramp | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 34.35 | 150.40 |
| suite7_case_10 | cooling_ramp | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 23.38 | 226.11 |
| suite7_case_11 | multi_keyframe | `keyframes` | skin | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 58.71 | 428.92 |
| suite7_case_12 | multi_keyframe | `keyframes` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 57.33 | 296.54 |
| suite7_case_13 | multi_keyframe | `keyframes` | skin | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 82.43 | 338.25 |
| suite7_case_14 | multi_keyframe | `keyframes` | skin | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 16.02 | 77.67 |
| suite7_case_15 | multi_keyframe | `keyframes` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 48.11 | 242.50 |
| suite7_case_16 | path_dependence | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 17.74 | 74.86 |
| suite7_case_17 | path_dependence | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 19.69 | 77.54 |
| suite7_case_18 | path_dependence | `ramp` | skin | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 21.87 | 384.35 |
| suite7_case_19 | path_dependence | `ramp` | skin | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 19.93 | 387.28 |
| suite7_case_20 | boundary_stress | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 10.53 | 135.32 |
| suite7_case_21 | boundary_stress | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 5.41 | 129.50 |
| suite7_case_22 | boundary_stress | `ramp` | glass | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 59.33 | 201.27 |
| suite7_case_23 | boundary_stress | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (1) vs 2/2 (2) | 1.81 | 94.13 |
| suite7_case_24 | control | `ramp` | blotter | ✓ | ✓ | const | 2/2 (2) vs 2/2 (2) | 1.83 | 132.88 |
| suite7_case_25 | control | `ramp` | blotter | ✓ | ✓ | ✓ | - | 22.21 | 67.70 |
| suite7_case_26 | default_temp | `default` | blotter | ✓ | ✓ | const | 2/2 (2) vs 2/2 (2) | 1.64 | 120.85 |
| suite7_case_27 | default_temp | `default` | skin | ✓ | ✓ | const | 2/2 (2) vs 2/2 (2) | 1.72 | 133.05 |
| suite7_case_28 | default_temp | `default` | glass | ✓ | ✓ | const | 2/2 (2) vs 2/2 (2) | 1.39 | 92.74 |
| suite7_case_29 | constant_temp | `constant` | blotter | ✓ | ✓ | const | 2/2 (2) vs 2/2 (2) | 1.72 | 125.90 |
| suite7_case_30 | constant_temp | `constant` | blotter | ✓ | ✓ | const | 2/2 (2) vs 2/2 (2) | 1.78 | 122.36 |
| suite7_case_31 | constant_temp | `constant` | blotter | ✓ | ✓ | const | 2/2 (2) vs 2/2 (2) | 1.73 | 121.08 |
| suite7_case_32 | constant_temp | `constant` | blotter | ✓ | ✓ | const | 2/2 (2) vs 2/2 (2) | 1.71 | 121.05 |
| suite7_case_33 | interpolation_formats | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 11.16 | 137.40 |
| suite7_case_34 | interpolation_formats | `keyframes` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 17.08 | 111.98 |
| suite7_case_35 | interpolation_formats | `keyframes` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 15.57 | 105.36 |

**Cold-Cache C Latency:** mean `19.91 ms`, p95 `58.90 ms` vs **Python Fallback:** mean `172.26 ms`, p95 `385.23 ms` (**8.7× speedup**).