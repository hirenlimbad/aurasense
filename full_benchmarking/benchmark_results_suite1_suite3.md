# AuraSense Benchmark Report: Suite 1 (Notes & Temperature) + Suite 3 (Crossovers — Strict Protocol)

- **Runtime:** 429.17s (CPU, `UserSemanticEngine`, grid-invariant causal adaptation)
- **Suite 1 Fixes Applied:** Strictly interior non-overlapping phase points (zero boundary overlap), Majority-of-Interior ($\ge 50\%$) & Midpoint matching (no `any()` max-pooling), strict Precise matching (coarse-to-15-synonym expansion removed), Strict ML vs Production Heuristic comparison.
- **Suite 3 Fixes Applied:** Expanded to **40 cases** (34 crossovers including 9 multi-component solvent-diluted formulas + 6 controls), tracks audible dominance (`OAV >= 1.0`), separates crossover timing (`N=34`) from controls (`N=6`), evaluates semantics strictly at `t_a` and `t_b`.

## Suite 1: Notes-Based Accuracy (`bench1.json`, N = 35)

| Mode & Criterion | Top | Heart | Base | Heart + Base | All 3 Correct | Mean Phase Duration Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Strict ML** — Broad Conformal (Majority Interior) | 35 (100.0%) | 33 (94.3%) | 32 (91.4%) | 32 (91.4%) | 32 (91.4%) | 95.2% |
| **Strict ML** — Broad Conformal (Midpoint) | 35 (100.0%) | 33 (94.3%) | 32 (91.4%) | 32 (91.4%) | 32 (91.4%) | 95.2% |
| **Strict ML** — Top-1 Single Scent (Majority Interior) | 32 (91.4%) | 30 (85.7%) | 28 (80.0%) | 26 (74.3%) | 25 (71.4%) | 85.7% |
| **Strict ML** — Precise Fine/Specialist (Majority Interior) | 23 (65.7%) | 19 (54.3%) | 19 (54.3%) | 12 (34.3%) | 7 (20.0%) | 58.1% |
| Production Overrides — Broad Conformal (Majority Interior) | 35 (100.0%) | 33 (94.3%) | 32 (91.4%) | 32 (91.4%) | 32 (91.4%) | 94.5% |
| Production Overrides — Top-1 Single Scent (Majority Interior) | 29 (82.9%) | 30 (85.7%) | 26 (74.3%) | 25 (71.4%) | 22 (62.9%) | 81.9% |
| Production Overrides — Precise Fine/Specialist (Majority Interior) | 22 (62.9%) | 20 (57.1%) | 19 (54.3%) | 12 (34.3%) | 7 (20.0%) | 58.3% |

### Suite 1 Breakdown by Temperature (Strict ML — Broad Conformal Majority-of-Interior)

| Temp (°C) | N | Top | Heart | Base | Heart + Base | All 3 Correct |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 15.0 | 5 | 5 (100.0%) | 5 (100.0%) | 4 (80.0%) | 4 (80.0%) | 4 (80.0%) |
| 22.0 | 10 | 10 (100.0%) | 9 (90.0%) | 9 (90.0%) | 9 (90.0%) | 9 (90.0%) |
| 32.0 | 9 | 9 (100.0%) | 9 (100.0%) | 9 (100.0%) | 9 (100.0%) | 9 (100.0%) |
| 37.0 | 7 | 7 (100.0%) | 7 (100.0%) | 7 (100.0%) | 7 (100.0%) | 7 (100.0%) |
| 42.0 | 4 | 4 (100.0%) | 3 (75.0%) | 3 (75.0%) | 3 (75.0%) | 3 (75.0%) |

## Suite 3: Crossover Detection (`bench3.json`, N = 40: 34 Crossovers + 6 Controls)

| Metric | Strict ML Mode | Production Mode (Lookups + Overrides) |
| :--- | ---: | ---: |
| **Actual Crossovers (N = 34): Audible Flip A→B (Anywhere)** | 70.6% (24/34) | 73.5% (25/34) |
| **Actual Crossovers (N = 34): In-Window Timing Accuracy** | **14.7%** (5/34) | **17.6%** (6/34) |
| **Actual Crossovers (N = 34): Strict Full Pass (t_a + Window + t_b)** | **14.7%** (5/34) | **17.6%** (6/34) |
| **Median Absolute / Log10 Timing Error** | 4.73h / 0.61 dec | 3.00h / 0.60 dec |
| **Controls (N = 6): Stability / Co-Dominance Pass** | 83.3% (5/6) | 100.0% (6/6) |
| **Strict Semantic Broad Accuracy (Exact `t_a` & `t_b`, All 40)** | 90.0% (36/40) | 90.0% (36/40) |

### Suite 3 Breakdown by Crossover Type (Strict ML Mode)

| Crossover Type | N | Audible Flip / Stable | In-Window Timing | Strict Full Pass | Semantic Exact `t_a & t_b` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `control_no_crossover` | 6 | 5/6 (83.3%) | N/A (control) | 5/6 (83.3%) | 6/6 (100.0%) |
| `multi_component_solvent` | 9 | 5/9 (55.6%) | 0/9 (0.0%) | 0/9 (0.0%) | 7/9 (77.8%) |
| `ratio_driven` | 5 | 3/5 (60.0%) | 0/5 (0.0%) | 0/5 (0.0%) | 3/5 (60.0%) |
| `sharp_top_to_base` | 8 | 8/8 (100.0%) | 4/8 (50.0%) | 4/8 (50.0%) | 8/8 (100.0%) |
| `subtle_adjacent` | 7 | 4/7 (57.1%) | 0/7 (0.0%) | 0/7 (0.0%) | 7/7 (100.0%) |
| `temp_shifted` | 5 | 4/5 (80.0%) | 1/5 (20.0%) | 1/5 (20.0%) | 5/5 (100.0%) |

### Suite 3 Detailed Cases (Strict ML Mode)

| ID | Type | Temp | Exp Flip | Observed (at `t_a` → `t_b`) | Cross t (Exp Window) | Time OK | Strict Pass | Sem `t_a/t_b` |
| :--- | :--- | ---: | :---: | :--- | :--- | :---: | :---: | :---: |
| suite3_case_01 | `sharp_top_to_base` | 22°C | True | d-Limonene → Vanillin | 1.5h ([0.5, 2.0]h) | ✓ | ✓ | ✓/✓ |
| suite3_case_02 | `sharp_top_to_base` | 22°C | True | Ethyl Butyrate → Coumarin | 0.75h ([0.25, 1.0]h) | ✓ | ✓ | ✓/✓ |
| suite3_case_03 | `sharp_top_to_base` | 22°C | True | cis-3-Hexenol → Ethylene Brassylate | 6.0h ([0.5, 2.5]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_04 | `sharp_top_to_base` | 22°C | True | Linalyl Acetate → Linalyl Acetate | 24.0h ([1.5, 4.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_05 | `sharp_top_to_base` | 22°C | True | Octanal → Santalol | 8.0h ([1.0, 3.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_06 | `sharp_top_to_base` | 22°C | True | Eucalyptol → Patchoulol | 4.0h ([0.5, 2.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_07 | `sharp_top_to_base` | 22°C | True | Isoamyl Acetate → Guaiacol | 0.5h ([0.3, 1.2]h) | ✓ | ✓ | ✓/✓ |
| suite3_case_08 | `sharp_top_to_base` | 22°C | True | alpha-Pinene → Ethyl Maltol | 1.0h ([0.4, 1.5]h) | ✓ | ✓ | ✓/✓ |
| suite3_case_09 | `subtle_adjacent` | 22°C | True | Linalool → Geraniol | 4.0h ([1.5, 3.5]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_10 | `subtle_adjacent` | 22°C | True | cis-3-Hexenol → cis-3-Hexenol | 8.0h ([0.75, 2.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_11 | `subtle_adjacent` | 22°C | True | Eugenol → Eugenol | None ([1.5, 3.5]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_12 | `subtle_adjacent` | 22°C | True | Phenethyl Alcohol → Phenethyl Alcohol | None ([2.0, 4.5]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_13 | `subtle_adjacent` | 22°C | True | Methyl Anthranilate → Methyl Anthranilate | None ([2.5, 5.5]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_14 | `subtle_adjacent` | 22°C | True | alpha-Damascone → Cashmeran | 2.0h ([3.0, 6.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_15 | `subtle_adjacent` | 22°C | True | 2-Methylundecanal → 2-Methylundecanal | 36.0h ([2.0, 4.5]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_16 | `ratio_driven` | 22°C | True | Cedrol → Cedrol | None ([0.8, 2.5]h) | ✗ | ✗ | ✗/✓ |
| suite3_case_17 | `ratio_driven` | 22°C | True | Citronellol → Citronellol | 48.0h ([3.0, 6.0]h) | ✗ | ✗ | ✓/✗ |
| suite3_case_18 | `ratio_driven` | 22°C | True | Ethyl Vanillin → Ethyl Vanillin | None ([1.5, 4.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_19 | `ratio_driven` | 22°C | True | Beta-Caryophyllene → Beta-Caryophyllene | 48.0h ([2.0, 5.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_20 | `ratio_driven` | 22°C | True | 1-Octen-3-one → 1-Octen-3-one | 6.0h ([0.3, 1.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_21 | `temp_shifted` | 15°C | True | Myrcene → Cinnamaldehyde | 1.5h ([2.5, 5.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_22 | `temp_shifted` | 15°C | True | Hexyl Acetate → Indole | 3.0h ([3.0, 6.0]h) | ✓ | ✓ | ✓/✓ |
| suite3_case_23 | `temp_shifted` | 32°C | True | Linalool → Coumarin | 3.0h ([0.4, 1.2]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_24 | `temp_shifted` | 32°C | True | Octanal → Nootkatone | 1.0h ([0.3, 0.9]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_25 | `temp_shifted` | 40°C | True | p-Cresol → p-Cresol | None ([0.15, 0.5]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_26 | `control_no_crossover` | 22°C | False | Citronellol → Geraniol | None (N/A (control)) | N/A | ✓ | ✓/✓ |
| suite3_case_27 | `control_no_crossover` | 22°C | False | Ambroxan → Ambroxan | None (N/A (control)) | N/A | ✓ | ✓/✓ |
| suite3_case_28 | `control_no_crossover` | 22°C | False | d-Limonene → None (Sub-threshold) | None (N/A (control)) | N/A | ✓ | ✓/✓ |
| suite3_case_29 | `control_no_crossover` | 22°C | False | Benzyl Alcohol → Ethyl Maltol | None (N/A (control)) | N/A | ✗ | ✓/✓ |
| suite3_case_30 | `control_no_crossover` | 22°C | False | Vanillin → Ethyl Vanillin | None (N/A (control)) | N/A | ✓ | ✓/✓ |
| suite3_case_31 | `multi_component_solvent` | 22°C | True | d-Limonene → Ambroxan | 6.0h ([0.5, 4.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_32 | `multi_component_solvent` | 22°C | True | cis-3-Hexenol → Ethylene Brassylate | 8.0h ([1.0, 6.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_33 | `multi_component_solvent` | 32°C | True | Eugenol → Eugenol | None ([2.0, 8.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_34 | `multi_component_solvent` | 22°C | True | Ethyl Butyrate → Geraniol | 18.0h ([1.0, 6.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_35 | `multi_component_solvent` | 22°C | True | alpha-Pinene → Coumarin | 18.0h ([0.5, 4.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_36 | `multi_component_solvent` | 22°C | True | Galaxolide → Galaxolide | None ([0.5, 4.0]h) | ✗ | ✗ | ✗/✓ |
| suite3_case_37 | `multi_component_solvent` | 37°C | True | Iso E Super → Calone | None ([0.25, 2.5]h) | ✗ | ✗ | ✗/✗ |
| suite3_case_38 | `multi_component_solvent` | 15°C | True | Octanal → Ethyl Maltol | 8.0h ([1.0, 6.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_39 | `multi_component_solvent` | 22°C | True | Phenethyl Alcohol → Eugenol | None ([1.5, 8.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_40 | `control_no_crossover` | 22°C | False | Vanillin → Ethyl Vanillin | None (N/A (control)) | N/A | ✓ | ✓/✓ |
