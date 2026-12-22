# AuraSense Benchmark Report: Suite 1 (Notes & Temperature) + Suite 3 (Crossovers — Strict Protocol)

- **Runtime:** 486.23s (CPU, `UserSemanticEngine`, grid-invariant causal adaptation)
- **Suite 1 Fixes Applied:** Strictly interior non-overlapping phase points (zero boundary overlap), Majority-of-Interior ($\ge 50\%$) & Midpoint matching (no `any()` max-pooling), strict Precise matching (coarse-to-15-synonym expansion removed), Strict ML vs Production Heuristic comparison.
- **Suite 3 Fixes Applied:** Expanded to **40 cases** (34 crossovers including 9 multi-component solvent-diluted formulas + 6 controls), tracks audible dominance (`OAV >= 1.0`), separates crossover timing (`N=34`) from controls (`N=6`), evaluates semantics strictly at `t_a` and `t_b`.

## Suite 1: Notes-Based Accuracy (`bench1.json`, N = 35)

| Mode & Criterion | Top | Heart | Base | Heart + Base | All 3 Correct | Mean Phase Duration Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Strict ML** — Broad Conformal (Majority Interior) | 35 (100.0%) | 34 (97.1%) | 33 (94.3%) | 33 (94.3%) | 33 (94.3%) | 96.4% |
| **Strict ML** — Broad Conformal (Midpoint) | 35 (100.0%) | 34 (97.1%) | 33 (94.3%) | 33 (94.3%) | 33 (94.3%) | 96.4% |
| **Strict ML** — Top-1 Single Scent (Majority Interior) | 28 (80.0%) | 32 (91.4%) | 29 (82.9%) | 28 (80.0%) | 23 (65.7%) | 83.4% |
| **Strict ML** — Precise Fine/Specialist (Majority Interior) | 19 (54.3%) | 18 (51.4%) | 15 (42.9%) | 10 (28.6%) | 4 (11.4%) | 50.1% |
| Production Overrides — Broad Conformal (Majority Interior) | 34 (97.1%) | 34 (97.1%) | 32 (91.4%) | 32 (91.4%) | 31 (88.6%) | 95.2% |
| Production Overrides — Top-1 Single Scent (Majority Interior) | 27 (77.1%) | 28 (80.0%) | 28 (80.0%) | 23 (65.7%) | 20 (57.1%) | 78.9% |
| Production Overrides — Precise Fine/Specialist (Majority Interior) | 18 (51.4%) | 19 (54.3%) | 18 (51.4%) | 11 (31.4%) | 5 (14.3%) | 51.8% |

### Suite 1 Breakdown by Temperature (Strict ML — Broad Conformal Majority-of-Interior)

| Temp (°C) | N | Top | Heart | Base | Heart + Base | All 3 Correct |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 15.0 | 5 | 5 (100.0%) | 5 (100.0%) | 4 (80.0%) | 4 (80.0%) | 4 (80.0%) |
| 22.0 | 10 | 10 (100.0%) | 9 (90.0%) | 9 (90.0%) | 9 (90.0%) | 9 (90.0%) |
| 32.0 | 9 | 9 (100.0%) | 9 (100.0%) | 9 (100.0%) | 9 (100.0%) | 9 (100.0%) |
| 37.0 | 7 | 7 (100.0%) | 7 (100.0%) | 7 (100.0%) | 7 (100.0%) | 7 (100.0%) |
| 42.0 | 4 | 4 (100.0%) | 4 (100.0%) | 4 (100.0%) | 4 (100.0%) | 4 (100.0%) |

## Suite 3: Crossover Detection (`bench3.json`, N = 40: 34 Crossovers + 6 Controls)

| Metric | Strict ML Mode | Production Mode (Lookups + Overrides) |
| :--- | ---: | ---: |
| **Actual Crossovers (N = 34): Audible Flip A→B (Anywhere)** | 73.5% (25/34) | 73.5% (25/34) |
| **Actual Crossovers (N = 34): In-Window Timing Accuracy** | **23.5%** (8/34) | **23.5%** (8/34) |
| **Actual Crossovers (N = 34): Strict Full Pass (t_a + Window + t_b)** | **20.6%** (7/34) | **23.5%** (8/34) |
| **Median Absolute / Log10 Timing Error** | 3.55h / 0.51 dec | 2.19h / 0.44 dec |
| **Controls (N = 6): Stability / Co-Dominance Pass** | 50.0% (3/6) | 83.3% (5/6) |
| **Strict Semantic Broad Accuracy (Exact `t_a` & `t_b`, All 40)** | 87.5% (35/40) | 92.5% (37/40) |

### Suite 3 Breakdown by Crossover Type (Strict ML Mode)

| Crossover Type | N | Audible Flip / Stable | In-Window Timing | Strict Full Pass | Semantic Exact `t_a & t_b` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `control_no_crossover` | 6 | 3/6 (50.0%) | N/A (control) | 3/6 (50.0%) | 6/6 (100.0%) |
| `multi_component_solvent` | 9 | 6/9 (66.7%) | 2/9 (22.2%) | 1/9 (11.1%) | 7/9 (77.8%) |
| `ratio_driven` | 5 | 1/5 (20.0%) | 0/5 (0.0%) | 0/5 (0.0%) | 2/5 (40.0%) |
| `sharp_top_to_base` | 8 | 8/8 (100.0%) | 5/8 (62.5%) | 5/8 (62.5%) | 8/8 (100.0%) |
| `subtle_adjacent` | 7 | 6/7 (85.7%) | 0/7 (0.0%) | 0/7 (0.0%) | 7/7 (100.0%) |
| `temp_shifted` | 5 | 4/5 (80.0%) | 1/5 (20.0%) | 1/5 (20.0%) | 5/5 (100.0%) |

### Suite 3 Detailed Cases (Strict ML Mode)

| ID | Type | Temp | Exp Flip | Observed (at `t_a` → `t_b`) | Cross t (Exp Window) | Time OK | Strict Pass | Sem `t_a/t_b` |
| :--- | :--- | ---: | :---: | :--- | :--- | :---: | :---: | :---: |
| suite3_case_01 | `sharp_top_to_base` | 22°C | True | d-Limonene → Vanillin | 1.0h ([0.5, 2.0]h) | ✓ | ✓ | ✓/✓ |
| suite3_case_02 | `sharp_top_to_base` | 22°C | True | Ethyl Butyrate → Coumarin | 0.75h ([0.25, 1.0]h) | ✓ | ✓ | ✓/✓ |
| suite3_case_03 | `sharp_top_to_base` | 22°C | True | cis-3-Hexenol → Ethylene Brassylate | 3.0h ([0.5, 2.5]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_04 | `sharp_top_to_base` | 22°C | True | Linalyl Acetate → Linalyl Acetate | 24.0h ([1.5, 4.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_05 | `sharp_top_to_base` | 22°C | True | Octanal → Santalol | 6.0h ([1.0, 3.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_06 | `sharp_top_to_base` | 22°C | True | Eucalyptol → Patchoulol | 2.0h ([0.5, 2.0]h) | ✓ | ✓ | ✓/✓ |
| suite3_case_07 | `sharp_top_to_base` | 22°C | True | Isoamyl Acetate → Guaiacol | 0.5h ([0.3, 1.2]h) | ✓ | ✓ | ✓/✓ |
| suite3_case_08 | `sharp_top_to_base` | 22°C | True | alpha-Pinene → Ethyl Maltol | 1.0h ([0.4, 1.5]h) | ✓ | ✓ | ✓/✓ |
| suite3_case_09 | `subtle_adjacent` | 22°C | True | Linalool → Linalool | 12.0h ([1.5, 3.5]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_10 | `subtle_adjacent` | 22°C | True | cis-3-Hexenol → cis-3-Hexenol | 6.0h ([0.75, 2.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_11 | `subtle_adjacent` | 22°C | True | Eugenol → Eugenol | 0.1h ([1.5, 3.5]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_12 | `subtle_adjacent` | 22°C | True | Phenethyl Alcohol → Phenethyl Alcohol | None ([2.0, 4.5]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_13 | `subtle_adjacent` | 22°C | True | Methyl Anthranilate → Methyl Anthranilate | 0.05h ([2.5, 5.5]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_14 | `subtle_adjacent` | 22°C | True | alpha-Damascone → Cashmeran | 8.0h ([3.0, 6.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_15 | `subtle_adjacent` | 22°C | True | 2-Methylundecanal → 2-Methylundecanal | 36.0h ([2.0, 4.5]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_16 | `ratio_driven` | 22°C | True | Cedrol → Cedrol | 0.1h ([0.8, 2.5]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_17 | `ratio_driven` | 22°C | True | Citronellol → Citronellol | None ([3.0, 6.0]h) | ✗ | ✗ | ✓/✗ |
| suite3_case_18 | `ratio_driven` | 22°C | True | Calone → Calone | None ([1.5, 4.0]h) | ✗ | ✗ | ✓/✗ |
| suite3_case_19 | `ratio_driven` | 22°C | True | Beta-Caryophyllene → Beta-Caryophyllene | None ([2.0, 5.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_20 | `ratio_driven` | 22°C | True | 1-Octen-3-one → 1-Octen-3-one | None ([0.3, 1.0]h) | ✗ | ✗ | ✓/✗ |
| suite3_case_21 | `temp_shifted` | 15°C | True | Myrcene → Cinnamaldehyde | 1.5h ([2.5, 5.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_22 | `temp_shifted` | 15°C | True | Hexyl Acetate → Indole | 4.0h ([3.0, 6.0]h) | ✓ | ✓ | ✓/✓ |
| suite3_case_23 | `temp_shifted` | 32°C | True | Linalool → Linalool | 8.0h ([0.4, 1.2]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_24 | `temp_shifted` | 32°C | True | Octanal → Nootkatone | 1.0h ([0.3, 0.9]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_25 | `temp_shifted` | 40°C | True | p-Cresol → p-Cresol | None ([0.15, 0.5]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_26 | `control_no_crossover` | 22°C | False | Citronellol → Citronellol | None (N/A (control)) | N/A | ✓ | ✓/✓ |
| suite3_case_27 | `control_no_crossover` | 22°C | False | Ambroxan → Ambroxan | None (N/A (control)) | N/A | ✓ | ✓/✓ |
| suite3_case_28 | `control_no_crossover` | 22°C | False | d-Limonene → None (Sub-threshold) | None (N/A (control)) | N/A | ✗ | ✓/✓ |
| suite3_case_29 | `control_no_crossover` | 22°C | False | Benzyl Alcohol → Ethyl Maltol | None (N/A (control)) | N/A | ✗ | ✓/✓ |
| suite3_case_30 | `control_no_crossover` | 22°C | False | Vanillin → Vanillin | None (N/A (control)) | N/A | ✗ | ✓/✓ |
| suite3_case_31 | `multi_component_solvent` | 22°C | True | Linalool → Ambroxan | 3.0h ([0.5, 4.0]h) | ✓ | ✗ | ✓/✓ |
| suite3_case_32 | `multi_component_solvent` | 22°C | True | cis-3-Hexenol → Ethylene Brassylate | 6.0h ([1.0, 6.0]h) | ✓ | ✓ | ✓/✓ |
| suite3_case_33 | `multi_component_solvent` | 32°C | True | Eugenol → Eugenol | 36.0h ([2.0, 8.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_34 | `multi_component_solvent` | 22°C | True | Ethyl Butyrate → Geraniol | 18.0h ([1.0, 6.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_35 | `multi_component_solvent` | 22°C | True | Linalool → Patchoulol | 12.0h ([0.5, 4.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_36 | `multi_component_solvent` | 22°C | True | Galaxolide → Galaxolide | None ([0.5, 4.0]h) | ✗ | ✗ | ✗/✓ |
| suite3_case_37 | `multi_component_solvent` | 37°C | True | Iso E Super → Calone | None ([0.25, 2.5]h) | ✗ | ✗ | ✗/✗ |
| suite3_case_38 | `multi_component_solvent` | 15°C | True | Octanal → Ethyl Maltol | 8.0h ([1.0, 6.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_39 | `multi_component_solvent` | 22°C | True | Phenethyl Alcohol → Eugenol | None ([1.5, 8.0]h) | ✗ | ✗ | ✓/✓ |
| suite3_case_40 | `control_no_crossover` | 22°C | False | None (Sub-threshold) → None (Sub-threshold) | None (N/A (control)) | N/A | ✓ | ✓/✓ |
