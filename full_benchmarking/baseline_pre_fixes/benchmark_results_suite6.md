# AuraSense Benchmark Report: Suite 6 (Overall Temperature Sensitivity — Full 35 Formulas)

- **Runtime:** 540.58s (CPU, Strict ML Mode, Temperature Sweep: `[15.0, 22.0, 32.0, 37.0, 45.0]` °C)
- **Protocol Fixes Applied:** Evaluates **all 35 `bench1.json` formulas** (removing cherry-picked omission of failing cases), evaluates **all 34 actual crossovers** in `bench3.json` with strict audible dominance and fine grid (`t_cross(15°C) > t_cross(45°C)`), and validates Clausius-Clapeyron `VP(T)` against NIST Antoine curves.

## 1. Physical Temperature Monotonicity & NIST Antoine Validation

- **Headspace Flux Strictly Increasing ($15\to 45^\circ\text{C}$):** 5/5 (100.0%)
- **4h Remaining Mass Monotonic Non-Increasing ($15\to 45^\circ\text{C}$):** 5/5 (100.0%)
- **NIST Antoine $\log_{10} P_{\text{vap}}(T)$ MAE (Water + Ethanol, 15–45 °C):** **0.193** log10 mmHg
- **Crossover Acceleration Monotonic Non-Increasing:** 30/34 (88.2%)
- **Crossover Strictly Accelerated ($t_{\text{cross}}(15^\circ\text{C}) > t_{\text{cross}}(45^\circ\text{C})$):** **27/34 (79.4%)**

### Crossover Time $t_{\text{cross}}$ (hours) vs. Temperature (All 34 Crossovers)

| Crossover Case | 15°C | 22°C | 32°C | 37°C | 45°C | Mono | Strict (`15>45`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| suite3_case_01 | 1.5h | 1.0h | 0.5h | 0.25h | 0.25h | ✓ | ✓ |
| suite3_case_02 | 1.5h | 0.75h | 0.5h | 0.25h | 0.25h | ✓ | ✓ |
| suite3_case_03 | 6.0h | 3.0h | 1.5h | 1.0h | 0.75h | ✓ | ✓ |
| suite3_case_04 | 36.0h | 24.0h | 12.0h | 8.0h | 6.0h | ✓ | ✓ |
| suite3_case_05 | None | 6.0h | 3.0h | 3.0h | 1.5h | ✓ | ✓ |
| suite3_case_06 | 3.0h | 2.0h | 0.75h | 0.5h | 0.5h | ✓ | ✓ |
| suite3_case_07 | 0.75h | 0.5h | 0.25h | 0.25h | 0.1h | ✓ | ✓ |
| suite3_case_08 | 1.5h | 1.0h | 0.5h | 0.25h | 0.25h | ✓ | ✓ |
| suite3_case_09 | 18.0h | 12.0h | 6.0h | 4.0h | 2.0h | ✓ | ✓ |
| suite3_case_10 | 8.0h | 6.0h | 3.0h | 1.5h | 1.0h | ✓ | ✓ |
| suite3_case_11 | 0.1h | 0.1h | 0.1h | 0.1h | 0.1h | ✓ | ✗ |
| suite3_case_12 | None | None | None | 36.0h | 18.0h | ✓ | ✓ |
| suite3_case_13 | 0.02h | 0.02h | 0.02h | 0.02h | 0.02h | ✓ | ✗ |
| suite3_case_14 | 12.0h | 8.0h | 6.0h | 4.0h | 3.0h | ✓ | ✓ |
| suite3_case_15 | 36.0h | 36.0h | 18.0h | 12.0h | 8.0h | ✓ | ✓ |
| suite3_case_16 | 0.1h | 0.1h | 0.1h | 0.1h | 0.1h | ✓ | ✗ |
| suite3_case_17 | None | None | 36.0h | 36.0h | 24.0h | ✓ | ✓ |
| suite3_case_18 | None | None | 12.0h | 8.0h | 6.0h | ✓ | ✓ |
| suite3_case_19 | None | None | None | None | None | ✗ | ✗ |
| suite3_case_20 | None | None | 3.0h | 2.0h | 1.0h | ✓ | ✓ |
| suite3_case_21 | 1.5h | 0.75h | 0.5h | 0.02h | 0.02h | ✓ | ✓ |
| suite3_case_22 | 4.0h | 2.0h | 1.0h | 0.75h | 0.5h | ✓ | ✓ |
| suite3_case_23 | 18.0h | 18.0h | 8.0h | 6.0h | 3.0h | ✓ | ✓ |
| suite3_case_24 | 4.0h | 2.0h | 1.0h | 0.75h | 0.5h | ✓ | ✓ |
| suite3_case_25 | None | None | None | None | None | ✗ | ✗ |
| suite3_case_31 | 6.0h | 3.0h | None | None | None | ✓ | ✓ |
| suite3_case_32 | 8.0h | 6.0h | 3.0h | 2.0h | 1.5h | ✓ | ✓ |
| suite3_case_33 | None | None | 36.0h | 36.0h | 18.0h | ✓ | ✓ |
| suite3_case_34 | 18.0h | 18.0h | 18.0h | 12.0h | 8.0h | ✓ | ✓ |
| suite3_case_35 | 18.0h | 12.0h | None | None | None | ✓ | ✓ |
| suite3_case_36 | None | None | None | None | 24.0h | ✗ | ✗ |
| suite3_case_37 | 0.1h | 0.05h | None | None | None | ✓ | ✓ |
| suite3_case_38 | 8.0h | 6.0h | 3.0h | 1.5h | 1.0h | ✓ | ✓ |
| suite3_case_39 | None | None | None | None | None | ✗ | ✗ |

## 2. Broad Note Accuracy Stability Across Temperatures (ALL 35 `bench1.json` Formulas — Majority-of-Interior)

| Temp (°C) | N | Top | Heart | Base | All 3 Correct | >= 1 Correct |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 15.0 | 35 | 100.0% | 94.3% | 85.7% | 85.7% | 100.0% |
| 22.0 | 35 | 100.0% | 94.3% | 88.6% | 88.6% | 100.0% |
| 32.0 | 35 | 100.0% | 97.1% | 94.3% | 94.3% | 100.0% |
| 37.0 | 35 | 100.0% | 97.1% | 97.1% | 94.3% | 100.0% |
| 45.0 | 35 | 100.0% | 97.1% | 97.1% | 94.3% | 100.0% |
