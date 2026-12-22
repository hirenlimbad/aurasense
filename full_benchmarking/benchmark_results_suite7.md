# AuraSense Benchmark Report: Suite 7 (Full Environment Temperature Mode & Interpolation Suite)

- **Runtime:** 162.52s (CPU, All 35 `bench7.json` Cases across 9 Categories + 2 Path-Dependence Pairs + 1 Constant Sweep + 8 Invalid Rejections — Zero Cherry-Picking)
- **Scope Beyond Suite 6:** Benchmarks all temperature schedule modes (`default`, explicit `constant`, 2-point `ramp`, multi-point `keyframes`, minute-based inputs, unsorted keyframes, step discontinuities), scalar/minute equivalence, C-vs-Python parity, chunk/Euler convergence, thermodynamic sandwich bounds, equal-mean path dependence, dynamic grid capture, NIST Antoine ramp MAE, and honest Top-1 Single-Scent vs. Broad Conformal semantics.

## 1. Executive Scorecard

| Pillar | Metric | Result |
| :--- | :--- | ---: |
| 1. Validity & Schedule Math | Formula + SMILES Validity | **35/35** |
| 1. Validity & Schedule Math | Piecewise-Linear & Mode Checkpoint Accuracy (`<= 0.05 °C`) | **35/35** |
| 1. Validity & Schedule Math | Invalid Schedule Rejections (`ValueError`) | **8/8** |
| 2. Numerical Integrity | Mass Conservation & Monotonic Depletion | **35/35** |
| 2. Numerical Integrity | C `run_ode_segment` vs Python Parity (`< 1e-9`) | **35/35** (max `Δm=9.99e-16`, `Δf=3.46e-14`) |
| 3. Discretization Convergence | Isolated `ΔT` Chunking (`dt=10s`, `0.25°C` vs `0.05°C`) | **6/6** (`<1%` mass, `<0.02` log10 flux) |
| 3. Discretization Convergence | Combined Euler+Chunk (`dt=10s,0.25°C` vs `2s,0.05°C`) | **6/6** (`<3%` mass, `<0.10` log10 flux) |
| 4. Thermodynamic Bounds | Isothermal Sandwich `M(T_max) <= M(T(t)) <= M(T_min)` | **27/27** (strict interior `97/102`) |
| 4. Thermodynamic Bounds | Crossover Time Sandwich `t_c(T_max) <= t_c(T(t)) <= t_c(T_min)` | **6/6** |
| 5. Dynamic Phenomena | Warming Re-Bloom / Cooling / Reversible Flux Legs | **25/26** |
| 5. Dynamic Phenomena | Warming Depletion (`M_warm < M_cold`) & Cooling Preservation (`M_cool > M_hot`) | **7/7** & **4/4** |
| 5. Dynamic Phenomena | Paired Path-Dependence Controls (Equal 30°C Mean) | **2/2** |
| 5. Controls & Modes | Default / Constant / Flat Scalar Equivalence (`< 1e-10`) & Minute Parity | **8/8** & **✓** |
| 5. Controls & Modes | Constant-Temp Sweep (15/25/37/45°C Mono) & Non-Odorant Control | **✓** & **✓** |
| 6. Stage 2/3 Semantics | Dynamic Grid Validity / Critical Point Coverage (`norm <= 0.06`) | **26/26** / **87/87** (exact `<=0.05h`: `85/87`) |
| 6. Stage 2/3 Semantics | **Top-1 Single-Scent Accuracy** (Hybrid / Strict ML) | **68/68 (100.0%)** / **68/68 (100.0%)** |
| 6. Stage 2/3 Semantics | Broad Conformal Accuracy (Hybrid / Strict ML) | **68/68 (100.0%)** / **68/68 (100.0%)** |
| 7. Runtime Latency | C `run_ode_segment` vs Python Fallback Mean (Speedup) | **56.73 ms** vs **496.75 ms** (**8.8×**) |
| 8. External Ground Truth | NIST Antoine Ramp MAE (`15↔45°C` / `-5→65°C` extreme) | **0.033** / **0.071** log10 mmHg |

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
| suite7_case_01 | warming_ramp | 0.007% | 0.0033 | 0.070% | 0.0034 | ✓ | ✓ |
| suite7_case_09 | cooling_ramp | 0.000% | 0.0036 | 2.189% | 0.0349 | ✓ | ✓ |
| suite7_case_11 | multi_keyframe | 0.004% | 0.0042 | 0.140% | 0.0098 | ✓ | ✓ |
| suite7_case_14 | multi_keyframe | 0.003% | 0.0036 | 0.611% | 0.0248 | ✓ | ✓ |
| suite7_case_20 | boundary_stress | 0.001% | 0.0032 | 0.028% | 0.0033 | ✓ | ✓ |
| suite7_case_22 | boundary_stress | 0.001% | 0.0043 | 0.045% | 0.0051 | ✓ | ✓ |

## 3. Crossover Timing Sandwich Under Dynamic Temperature

| Case | `T_min` | `T_max` | `t_cross(T_max)` | `t_cross(T(t))` | `t_cross(T_min)` | Pass |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| suite7_case_01 | 30.0°C | 40.0°C | 0.35h | 0.5h | 0.5h | ✓ |
| suite7_case_06 | 20.0°C | 45.0°C | 0.1667h | 0.5h | 0.5h | ✓ |
| suite7_case_07 | 18.0°C | 40.0°C | 0.35h | 0.35h | 1.5h | ✓ |
| suite7_case_09 | 12.0°C | 45.0°C | 0.35h | 0.5h | 4.0h | ✓ |
| suite7_case_11 | 19.0°C | 36.0°C | 0.1h | 0.1667h | 0.1667h | ✓ |
| suite7_case_20 | 25.0°C | 45.0°C | 0.95h | 2.5h | >4.0h | ✓ |

## 4. Paired Path-Dependence Controls (Identical Integral Mean Temperature = 30.0°C)

| Pair | Mean T (Early / Late) | Volatile Mass Early vs Late | `t_cross` (Early vs Late) | Late-Window Flux (Early vs Late) | Pass |
| :--- | :---: | :---: | :---: | :---: | :---: |
| pair_1_blotter | 30.0°C / 30.0°C | 0.4661 vs 1.2747 mg | 1.25h vs 2.0h | 0.0035 vs 0.0151 µg/s | ✓ |
| pair_2_skin | 30.0°C / 30.0°C | 0.0151 vs 0.3840 mg | 3.0h vs 5.0h | 0.0000 vs 0.0001 µg/s | ✓ |

## 5. Dynamic Thermal Flux & Bloom Legs

| Case | Window | Dir | Target | Flux `t_a` → `t_b` (µg/s) | Ratio | Pass |
| :--- | :--- | :---: | :--- | :--- | ---: | :---: |
| suite7_case_02 | 0.1667h → 2.0h | `up` | total | 0.00015 → 0.00073 | 4.70× | ✓ |
| suite7_case_03 | 0.5h → 1.5h | `up` | total | 0.03176 → 0.03845 | 1.21× | ✓ |
| suite7_case_04 | 0.5h → 3.0h | `up` | Vanillin | 0.00001 → 0.00006 | 12.80× | ✓ |
| suite7_case_07 | 0.25h → 2.0h | `down` | total | 1.63652 → 0.02557 | 0.02× | ✓ |
| suite7_case_08 | 0.5h → 4.0h | `down` | total | 0.04698 → 0.00443 | 0.09× | ✓ |
| suite7_case_09 | 0.1667h → 1.0h | `down` | total | 0.66405 → 0.00092 | 0.00× | ✓ |
| suite7_case_10 | 0.25h → 3.0h | `down` | total | 0.02691 → 0.00536 | 0.20× | ✓ |
| suite7_case_11 | 4.0h → 8.0h | `up` | total | 0.00679 → 0.00486 | 0.72× | ✗ |
| suite7_case_11 | 8.0h → 12.0h | `down` | total | 0.00486 → 0.00031 | 0.06× | ✓ |
| suite7_case_12 | 0.25h → 2.0h | `up` | total | 0.00086 → 0.00305 | 3.54× | ✓ |
| suite7_case_12 | 2.0h → 4.0h | `up` | total | 0.00305 → 0.01304 | 4.28× | ✓ |
| suite7_case_12 | 4.0h → 8.0h | `down` | total | 0.01304 → 0.00120 | 0.09× | ✓ |
| suite7_case_13 | 0.1h → 1.0h | `up` | total | 0.00020 → 0.00028 | 1.42× | ✓ |
| suite7_case_13 | 1.0h → 3.0h | `down` | total | 0.00028 → 0.00003 | 0.10× | ✓ |
| suite7_case_13 | 3.0h → 5.0h | `up` | total | 0.00003 → 0.00024 | 8.78× | ✓ |
| suite7_case_13 | 5.0h → 7.0h | `down` | total | 0.00024 → 0.00002 | 0.09× | ✓ |
| suite7_case_14 | 0.05h → 0.25h | `up` | Coumarin | 0.00045 → 0.00054 | 1.19× | ✓ |
| suite7_case_15 | 0.25h → 2.0h | `up` | Alpha-Santalol | 0.00014 → 0.00107 | 7.46× | ✓ |
| suite7_case_15 | 2.0h → 6.0h | `down` | total | 0.07701 → 0.00838 | 0.11× | ✓ |
| suite7_case_20 | 0.95h → 1.05h | `up` | total | 0.04214 → 0.09342 | 2.22× | ✓ |
| suite7_case_21 | 0.95h → 1.05h | `up` | total | 0.00658 → 0.01936 | 2.94× | ✓ |
| suite7_case_21 | 2.95h → 3.05h | `down` | total | 0.02468 → 0.00621 | 0.25× | ✓ |
| suite7_case_23 | 0.95h → 1.05h | `up` | total | 0.00631 → 0.02103 | 3.33× | ✓ |
| suite7_case_34 | 0.25h → 3.0h | `up` | Vanillin | 0.00003 → 0.00009 | 3.76× | ✓ |
| suite7_case_35 | 0.95h → 1.05h | `up` | total | 0.01977 → 0.10303 | 5.21× | ✓ |
| suite7_case_35 | 1.05h → 3.0h | `down` | total | 0.10303 → 0.02796 | 0.27× | ✓ |

## 6. Constant-Temperature Monotonicity Sweep & NIST Antoine Ramp Validation

**Explicit Constant Mode Monotonicity Sweep (15, 25, 37, 45C)** (Pass: `✓`)

| Case | Mode / Temp | 0h Flux (µg/s) | 2h Mass (mg) | `t_cross` (Lim→Lin) |
| :--- | ---: | ---: | ---: | ---: |
| suite7_case_29 | `15.0°C` | 0.8971 | 1.9037 | 0.75h |
| suite7_case_30 | `25.0°C` | 1.8827 | 1.6657 | 0.75h |
| suite7_case_31 | `37.0°C` | 4.2317 | 1.3362 | 0.5h |
| suite7_case_32 | `45.0°C` | 6.9490 | 1.0263 | 0.25h |

| Ramp Schedule | Molecule | Temp Span | MAE (`log10 mmHg`) | Max Err (`log10 mmHg`) | Samples |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `warming_15_to_45C` | Water | 15->45°C | 0.0242 | 0.0511 | 21 |
| `warming_15_to_45C` | Ethanol | 15->45°C | 0.0422 | 0.0928 | 21 |
| `cooling_45_to_15C` | Water | 45->15°C | 0.0242 | 0.0511 | 21 |
| `cooling_45_to_15C` | Ethanol | 45->15°C | 0.0422 | 0.0928 | 21 |
| `extreme_m5_to_65C` | Water | -5->65°C | 0.0540 | 0.1179 | 21 |
| `extreme_m5_to_65C` | Ethanol | -5->65°C | 0.0885 | 0.1724 | 21 |

## 7. Per-Case Summary (All 35 Cases)

| Case | Category | Mode | Sub | `ΔT_chk` | `C/Py` | Sandwich | Top-1 (Hyb/ML) / Broad (Hyb/ML) | C (ms) | Py (ms) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: |
| suite7_case_01 | warming_ramp | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 40.00 | 363.46 |
| suite7_case_02 | warming_ramp | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 34.84 | 545.60 |
| suite7_case_03 | warming_ramp | `ramp` | skin | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 19.25 | 357.73 |
| suite7_case_04 | warming_ramp | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 59.25 | 694.18 |
| suite7_case_05 | warming_ramp | `ramp` | skin | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 57.40 | 251.78 |
| suite7_case_06 | warming_ramp | `ramp` | glass | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 53.65 | 302.55 |
| suite7_case_07 | cooling_ramp | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 64.79 | 559.29 |
| suite7_case_08 | cooling_ramp | `ramp` | skin | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 55.11 | 785.58 |
| suite7_case_09 | cooling_ramp | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 91.29 | 429.39 |
| suite7_case_10 | cooling_ramp | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 57.42 | 736.78 |
| suite7_case_11 | multi_keyframe | `keyframes` | skin | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 187.50 | 1342.00 |
| suite7_case_12 | multi_keyframe | `keyframes` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 168.38 | 812.29 |
| suite7_case_13 | multi_keyframe | `keyframes` | skin | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 244.61 | 938.50 |
| suite7_case_14 | multi_keyframe | `keyframes` | skin | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 59.48 | 226.34 |
| suite7_case_15 | multi_keyframe | `keyframes` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 120.24 | 630.84 |
| suite7_case_16 | path_dependence | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 54.33 | 203.12 |
| suite7_case_17 | path_dependence | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 53.70 | 250.81 |
| suite7_case_18 | path_dependence | `ramp` | skin | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 60.20 | 1241.69 |
| suite7_case_19 | path_dependence | `ramp` | skin | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 58.22 | 1095.40 |
| suite7_case_20 | boundary_stress | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 30.91 | 395.28 |
| suite7_case_21 | boundary_stress | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 19.20 | 374.40 |
| suite7_case_22 | boundary_stress | `ramp` | glass | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 168.59 | 587.74 |
| suite7_case_23 | boundary_stress | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 5.09 | 277.06 |
| suite7_case_24 | control | `ramp` | blotter | ✓ | ✓ | const | 2/2 (2) vs 2/2 (2) | 3.51 | 327.33 |
| suite7_case_25 | control | `ramp` | blotter | ✓ | ✓ | ✓ | - | 72.72 | 211.98 |
| suite7_case_26 | default_temp | `default` | blotter | ✓ | ✓ | const | 2/2 (2) vs 2/2 (2) | 3.72 | 386.50 |
| suite7_case_27 | default_temp | `default` | skin | ✓ | ✓ | const | 2/2 (2) vs 2/2 (2) | 6.64 | 422.26 |
| suite7_case_28 | default_temp | `default` | glass | ✓ | ✓ | const | 2/2 (2) vs 2/2 (2) | 3.20 | 277.77 |
| suite7_case_29 | constant_temp | `constant` | blotter | ✓ | ✓ | const | 2/2 (2) vs 2/2 (2) | 3.71 | 331.86 |
| suite7_case_30 | constant_temp | `constant` | blotter | ✓ | ✓ | const | 2/2 (2) vs 2/2 (2) | 5.49 | 343.84 |
| suite7_case_31 | constant_temp | `constant` | blotter | ✓ | ✓ | const | 2/2 (2) vs 2/2 (2) | 3.98 | 363.84 |
| suite7_case_32 | constant_temp | `constant` | blotter | ✓ | ✓ | const | 2/2 (2) vs 2/2 (2) | 4.01 | 413.62 |
| suite7_case_33 | interpolation_formats | `ramp` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 32.27 | 373.27 |
| suite7_case_34 | interpolation_formats | `keyframes` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 40.95 | 257.73 |
| suite7_case_35 | interpolation_formats | `keyframes` | blotter | ✓ | ✓ | ✓ | 2/2 (2) vs 2/2 (2) | 41.84 | 274.33 |

**Cold-Cache C Latency:** mean `56.73 ms`, p95 `174.26 ms` vs **Python Fallback:** mean `496.75 ms`, p95 `1139.28 ms` (**8.8× speedup**).