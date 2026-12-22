# AuraSense Benchmark Report: Suite 3 v2.1 (Upgraded Dual-Layer Crossover Phase)

- **Runtime:** 424.88s (CPU, Dense 26-point log grid `[0.0..48.0]h`, continuous `[t_onset(30%), t_50(50%), t_complete(70%)]` phase interpolation)
- **Upgrades in v2.1:** Expanded Tier 1 to **25 pairs** (20 `high_contrast` + 5 `subtle_adjacent`) with tighter ~1-decade reference bands, **Rank Spearman $\rho(t_{50}, \text{TGSC}_A)$ + p-value**, **Fixed-Clock vs. Self-Phase semantics**, **Fixed-Base Ratio + Fixative Trapping** comparative physics laws, and **Physics-vs-Perception divergence diagnostics**.

## Executive Summary (Physics vs. Perception | Strict ML vs. Production)

| Tier & Metric | Strict ML — Layer 1 (Physics) | Strict ML — Layer 2 (Perception) | Production — Layer 1 (Physics) | Production — Layer 2 (Perception) |
| :--- | ---: | ---: | ---: | ---: |
| **Tier 1 (`N=25`): Rank Spearman $\rho(t_{50}, \text{TGSC}_A)$** | **0.8339** ($p=7.68e-07$) | **0.3638** ($p=0.0806$) | **0.8339** ($p=7.68e-07$) | **0.2098** ($p=0.3253$) |
| **Tier 1 (`N=25`): Flip Rate** | 23/25 (92.0%) | 24/25 (96.0%) | 23/25 (92.0%) | 24/25 (96.0%) |
| **Tier 1 (`N=25`): Phase Overlap (`~1 dec` band)** | 13/25 (52.0%) | 24/25 (96.0%) | 15/25 (60.0%) | 24/25 (96.0%) |
| **Tier 1 (`N=25`): Midpoint `t_50` in Band** | 9/25 (36.0%) | 16/25 (64.0%) | 9/25 (36.0%) | 16/25 (64.0%) |
| **Tier 1: Mean Log10 IoU / Median Band Err** | 0.108 / 0.0566 | 0.349 / 0.0 | 0.110 / 0.0406 | 0.440 / 0.0 |
| **Tier 1: Self-Phase vs. Fixed-Clock Semantics** | — | Self **24/25** / Fixed **24/25** | — | Self **23/25** / Fixed **23/25** |
| **Tier 2 (`N=8`): Full Ordered Pyramid (`T→H→B`)** | **6/8 (75.0%)** | **8/8 (100.0%)** | **6/8 (75.0%)** | **8/8 (100.0%)** |
| **Tier 2 (`N=8`): Self vs. Fixed All-3 Semantics** | — | Self **8/8** / Fixed **8/8** | — | Self **8/8** / Fixed **8/8** |
| **Tier 3 (`N=15`): Comparative Physics Laws** | **15/15 (100.0%)** | **12/15 (80.0%)** | **15/15 (100.0%)** | **15/15 (100.0%)** |
| **Tier 4 (`N=6`): Negative Controls** | **5/6 (83.3%)** | **6/6 (100.0%)** | **4/6 (66.7%)** | **5/6 (83.3%)** |

## Tier 1 Subtype Breakdown (`high_contrast` vs `subtle_adjacent`, Strict ML)

| Subtype | N | Phys Flip | Phys Ov | Phys Spearman $\rho$ | Perc Flip | Perc Ov | Perc `t_50` In-Band | Perc Spearman $\rho$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `high_contrast` | 20 | 18/20 | 8/20 | 0.7724 | 19/20 | 19/20 | 14/20 | 0.7446 |
| `subtle_adjacent` | 5 | 5/5 | 5/5 | 0.6325 | 5/5 | 5/5 | 2/5 | -0.527 |

## Tier 3 Comparative Laws Breakdown (Strict ML vs Production Perception)

| Law Type | N | Strict ML Physics | Strict ML Perception | Production Perception |
| :--- | ---: | ---: | ---: | ---: |
| `ratio_monotonic` | 4 | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) |
| `temp_monotonic` | 4 | 4/4 (100.0%) | 3/4 (75.0%) | 4/4 (100.0%) |
| `solvent_matrix` | 4 | 4/4 (100.0%) | 3/4 (75.0%) | 4/4 (100.0%) |
| `fixative_trapping` | 3 | 3/3 (100.0%) | 2/3 (66.7%) | 3/3 (100.0%) |

## Tier 1 Details: 25 Pairs (Strict ML)

| ID | Subtype | Title | Ref Band | Phys `[on–50–cmp]` | Phys Ov | Perc `[on–50–cmp]` | Perc Ov | Self A/B | Fixed A/B |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| t1_01 | `high_contrast` | Ethyl Butyrate (50%) -> Coumarin (50%) | [0.05, 0.8]h | [0.74–**0.88**–1.1]h | ✓ | [0.37–**0.59**–0.77]h | ✓ | ✓ | ✓/✓ |
| t1_02 | `high_contrast` | Isoamyl Acetate (60%) -> Guaiacol (40%) | [0.1, 1.5]h | [0.56–**0.65**–0.79]h | ✓ | [0.005–**0.34**–0.66]h | ✓ | ✓ | ✓/✓ |
| t1_03 | `high_contrast` | alpha-Pinene (60%) -> Ethyl Maltol (40%) | [0.15, 1.8]h | [2–**2.3**–2.8]h | ✗ | [0.029–**0.77**–1.3]h | ✓ | ✓ | ✓/✓ |
| t1_04 | `high_contrast` | Hexyl Acetate (55%) -> Indole (45%) | [0.2, 2.5]h | [3.4–**4**–4.7]h | ✗ | [0.005–**1.8**–4.4]h | ✓ | ✓ | ✓/✓ |
| t1_05 | `high_contrast` | d-Limonene (60%) -> Vanillin (40%) | [0.3, 3.0]h | [1.6–**1.9**–2.2]h | ✓ | [0.53–**0.73**–0.83]h | ✓ | ✓ | ✓/✓ |
| t1_06 | `high_contrast` | Eucalyptol (55%) -> Patchoulol (45%) | [0.3, 3.0]h | [2.2–**2.6**–3.1]h | ✓ | [0.89–**1.5**–2]h | ✓ | ✓ | ✓/✓ |
| t1_07 | `high_contrast` | cis-3-Hexenol (45%) -> Ethylene Brassylate (55%) | [0.3, 3.5]h | [6.1–**7.8**–10]h | ✗ | [1.6–**2.9**–3.8]h | ✓ | ✓ | ✓/✓ |
| t1_08 | `high_contrast` | Octanal (40%) -> alpha-Santalol (60%) | [0.5, 5.0]h | [7.4–**8.8**–11]h | ✗ | [2.9–**5.5**–8.7]h | ✓ | ✓ | ✓/✓ |
| t1_09 | `high_contrast` | d-Limonene (50%) -> Galaxolide (50%) | [0.3, 3.5]h | [4.2–**5**–6.1]h | ✗ | [0.081–**1.7**–2.7]h | ✓ | ✓ | ✓/✓ |
| t1_10 | `high_contrast` | Mata/Teixeira Ethanol/Limonene/Geraniol Archetype | [0.05, 0.8]h | [0.33–**0.4**–0.47]h | ✓ | [0.033–**0.17**–0.36]h | ✓ | ✓ | ✓/✓ |
| t1_11 | `high_contrast` | Mata/Teixeira Ethanol/Linalool/Vanillin Heart->Base | [0.8, 10.0]h | [11–**13**–16]h | ✗ | [0.11–**4.6**–7.1]h | ✓ | ✓ | ✓/✓ |
| t1_12 | `high_contrast` | Ethanol/Linalyl Acetate/Ambroxan on Skin (32C) | [1.0, 10.0]h | [23–**29**–35]h | ✗ | [0.0072–**8.9**–15]h | ✓ | ✓ | ✓/✓ |
| t1_13 | `high_contrast` | Ethyl Acetate (50%) -> Muscone (50%) | [0.02, 0.4]h | [0.19–**0.23**–0.29]h | ✓ | [0.0092–**0.054**–0.063]h | ✓ | ✓ | ✓/✓ |
| t1_14 | `high_contrast` | Hexanal (55%) -> gamma-Undecalactone (45%) | [0.05, 0.8]h | [0.72–**0.85**–1]h | ✓ | [0.38–**0.77**–1.1]h | ✓ | ✓ | ✓/✓ |
| t1_15 | `high_contrast` | Myrcene (50%) -> Cinnamaldehyde (50%) | [0.2, 2.5]h | [1.2–**1.4**–1.6]h | ✓ | [0.005–**0.71**–1.7]h | ✓ | ✓ | ✓/✓ |
| t1_16 | `high_contrast` | Benzaldehyde (55%) -> Piperonal (45%) | [0.2, 2.5]h | [7.3–**8.5**–9.9]h | ✗ | [0.54–**4.7**–8.7]h | ✓ | ✗ | ✗/✓ |
| t1_17 | `high_contrast` | Nonanal (50%) -> Cashmeran (50%) | [0.5, 6.0]h | [7–**8.3**–9.8]h | ✗ | [1.1–**7.1**–15]h | ✓ | ✓ | ✓/✓ |
| t1_18 | `high_contrast` | L-Menthol (50%) -> Cedrol (50%) | [0.5, 8.0]h | None (`wB:0.0368->0.0406`) | ✗ | [0.14–**27**–48+]h | ✓ | ✓ | ✓/✓ |
| t1_19 | `high_contrast` | Decanal (50%) -> Muscone (50%) | [1.0, 12.0]h | None (`wB:0.0006->0.1429`) | ✗ | [6.5–**19**–32]h | ✓ | ✓ | ✓/✓ |
| t1_20 | `high_contrast` | Benzyl Acetate (55%) -> Benzyl Salicylate (45%) | [1.0, 15.0]h | [40–**48**–48+]h | ✗ | None (`wB:0.1351->0.0`) | ✗ | ✓ | ✓/✓ |
| t1_21 | `subtle_adjacent` | Ethanol/Linalool/Geraniol Subtle Floral Shift | [0.8, 12.0]h | [5–**7.4**–9.7]h | ✓ | [0.005–**2.9**–9.9]h | ✓ | ✓ | ✓/✓ |
| t1_22 | `subtle_adjacent` | Ethanol/Citral/Eugenol Citrus->Spicy Shift | [1.0, 15.0]h | [0.055–**17**–26]h | ✓ | [0.01–**0.036**–32]h | ✓ | ✓ | ✓/✓ |
| t1_23 | `subtle_adjacent` | Ethanol/2-Phenylethanol/Beta-Ionone Rose->Violet | [1.0, 18.0]h | [0.029–**24**–38]h | ✓ | [0.005–**30**–48+]h | ✓ | ✓ | ✓/✓ |
| t1_24 | `subtle_adjacent` | Ethanol/Linalool/gamma-Undecalactone Floral->Peach | [0.8, 12.0]h | [8.5–**10**–12]h | ✓ | [0.057–**5.4**–9.5]h | ✓ | ✓ | ✓/✓ |
| t1_25 | `subtle_adjacent` | Ethanol/Beta-Caryophyllene/Cashmeran Woody Drydown | [2.0, 28.0]h | [4.8–**16**–24]h | ✓ | [0.01–**0.013**–28]h | ✓ | ✓ | ✓/✓ |

## Tier 2 Details: Multi-Component Top → Heart → Base Pyramids (Strict ML)

| ID | Sequence (`T → H → B`) | Phys `T→H` | Phys `H→B` | Phys Ord | Perc `T→H` | Perc `H→B` | Perc Ord | Sem Self | Sem Fixed `T/H/B` |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| t2_01 | d-Limonene → Linalool → Ambroxan | [0.22–**0.31**–0.41]h | [3.8–**4.3**–4.9]h | ✓ | [0.012–**0.08**–0.38]h | [0.071–**2.5**–3.4]h | ✓ | ✓ | ✓/✓/✓ |
| t2_02 | d-Limonene → Linalool → Vanillin | [0.03–**0.044**–0.06]h | [3.5–**4.2**–4.9]h | ✓ | [0.0066–**0.016**–0.056]h | [0.016–**1.5**–2]h | ✓ | ✓ | ✓/✓/✓ |
| t2_03 | d-Limonene → Linalool → Geraniol | [0.22–**0.28**–0.34]h | [2.7–**3.8**–4.9]h | ✓ | [0.0063–**0.16**–0.33]h | [0.005–**1.9**–5]h | ✓ | ✓ | ✓/✓/✓ |
| t2_04 | cis-3-Hexenol → Benzyl Acetate → Ethylene Brassylate | [0.005–**0.036**–11]h | [16–**19**–23]h | ✓ | [0.005–**0.046**–7+]h | [1.8–**5.1**–7.5]h | ✓ | ✓ | ✓/✓/✓ |
| t2_05 | alpha-Pinene → Linalool → Coumarin | [0.1–**0.13**–0.17]h | [5.7–**6.5**–7.6]h | ✓ | [0.0087–**0.088**–0.18]h | [0.005–**3.7**–5.4]h | ✓ | ✓ | ✓/✓/✓ |
| t2_06 | Ethyl Butyrate → Geraniol → Cedrol | [0.13–**0.25**–0.33]h | None (`wB:0.0678->0.1088`) | ✗ | [0.014–**0.25**–0.49]h | [0.24–**12**–48+]h | ✓ | ✓ | ✓/✓/✓ |
| t2_07 | Octanal → Eugenol → Vanillin | [0.42–**0.57**–0.73]h | None (`wB:0.0043->0.0851`) | ✗ | [0.037–**0.51**–1.3]h | [2.6–**22**–42]h | ✓ | ✓ | ✓/✓/✓ |
| t2_08 | Eucalyptol → 2-Phenylethanol → alpha-Santalol | [0.027–**0.037**–0.05]h | [5–**5.9**–6.9]h | ✓ | [0.0061–**0.019**–0.066]h | [2.2–**4**–6]h | ✓ | ✓ | ✓/✓/✓ |

## Tier 3 Details: Objective Comparative Laws (Strict ML)

| ID | Title | Phys `t_50` Values | Phys Pass | Perc `t_50` Values | Perc Pass |
| :--- | :--- | :--- | :---: | :--- | :---: |
| t3_ratio_01 | Fixed-Base Ratio Law: d-Limonene [2/8/20%] + 5% Vanillin in EtOH | 2%A:0.27, 8%A:0.32, 20%A:0.45 | ✓ | 2%A:0.09, 8%A:0.14, 20%A:0.25 | ✓ |
| t3_ratio_02 | Fixed-Base Ratio Law: Ethyl Butyrate [2/8/20%] + 5% Coumarin in EtOH | 2%A:0.13, 8%A:0.14, 20%A:0.15 | ✓ | 2%A:0.1, 8%A:0.1, 20%A:0.11 | ✓ |
| t3_ratio_03 | Fixed-Base Ratio Law: cis-3-Hexenol [2/8/20%] + 5% Ethylene Brassylate in EtOH | 2%A:0.94, 8%A:1.2, 20%A:1.59 | ✓ | 2%A:0.4, 8%A:0.6, 20%A:0.93 | ✓ |
| t3_ratio_04 | Fixed-Base Ratio Law: Eucalyptol [2/8/20%] + 5% Cedrol in EtOH | 2%A:0.36, 8%A:0.44, 20%A:0.56 | ✓ | 2%A:0.21, 8%A:0.28, 20%A:0.38 | ✓ |
| t3_temp_01 | Temp Law: d-Limonene (50%) -> Vanillin (50%) | 15C:3.71, 22C:2.05, 32C:0.88 | ✓ | 15C:None, 22C:0.72, 32C:0.32 | ✗ |
| t3_temp_02 | Temp Law: Eucalyptol (50%) -> Patchoulol (50%) | 15C:5.49, 22C:2.87, 32C:1.2 | ✓ | 15C:2.73, 22C:1.57, 32C:0.73 | ✓ |
| t3_temp_03 | Temp Law: alpha-Pinene (50%) -> Ethyl Maltol (50%) | 15C:5.08, 22C:2.79, 32C:1.24 | ✓ | 15C:1.53, 22C:0.84, 32C:0.38 | ✓ |
| t3_temp_04 | Temp Law: EtOH/Limonene/Ambroxan | 15C:2.41, 22C:1.32, 32C:0.58 | ✓ | 15C:0.78, 22C:0.45, 32C:0.2 | ✓ |
| t3_solv_01 | Solvent Law: d-Limonene/Vanillin (EtOH vs TEC) | 80% Ethanol:0.44, 70% Triethyl Citrate:4.0 | ✓ | 80% Ethanol:0.15, 70% Triethyl Citrate:None | ✗ |
| t3_solv_02 | Solvent Law: cis-3-Hexenol/Ethylene Brassylate (EtOH vs DPG) | 80% Ethanol:1.57, 70% Dipropylene Glycol:16.0 | ✓ | 80% Ethanol:0.72, 70% Dipropylene Glycol:4.32 | ✓ |
| t3_solv_03 | Solvent Law: Ethyl Butyrate/Coumarin (EtOH vs IPM) | 80% Ethanol:0.19, 70% Isopropyl Myristate:0.85 | ✓ | 80% Ethanol:0.14, 70% Isopropyl Myristate:0.54 | ✓ |
| t3_solv_04 | Solvent Law: alpha-Pinene/Cedrol (EtOH vs DPG) | 80% Ethanol:0.28, 70% Dipropylene Glycol:0.41 | ✓ | 80% Ethanol:0.13, 70% Dipropylene Glycol:0.16 | ✓ |
| t3_fix_01 | Fixative Trapping: d-Limonene(10)/Vanillin(10) in TEC [0/30/60%] | 0%TC:0.44, 30%TC:1.8, 60%TC:3.06 | ✓ | 0%TC:0.15, 30%TC:0.36, 60%TC:None | ✗ |
| t3_fix_02 | Fixative Trapping: cis-3-Hexenol(10)/Ethylene Brassylate(10) in DPG [0/30/60%] | 0%DG:1.57, 30%DG:8.51, 60%DG:13.35 | ✓ | 0%DG:0.72, 30%DG:2.73, 60%DG:3.8 | ✓ |
| t3_fix_03 | Fixative Trapping: Ethyl Butyrate(10)/Coumarin(10) in IPM [0/30/60%] | 0%IM:0.19, 30%IM:0.46, 60%IM:0.73 | ✓ | 0%IM:0.14, 30%IM:0.3, 60%IM:0.47 | ✓ |

## Tier 4 Details: Valid Negative Controls (Strict ML)

| ID | Title | Type | Eval Window | Phys `wB` Range | Phys Pass | Perc `wB` Range | Perc Pass |
| :--- | :--- | :--- | ---: | :--- | :---: | :--- | :---: |
| t4_01 | Co-Dominant Rose Alcohols (Geraniol + Citronellol) | `co_dominant` | 0–12h | [0.538, 0.604] | ✓ | [0.506, 0.533] | ✓ |
| t4_02 | Co-Dominant Monoterpenes within 1h Lifespan | `co_dominant` | 0–1h | [0.447, 0.533] | ✓ | [0.449, 0.484] | ✓ |
| t4_03 | Co-Dominant Vanilla Phenols (Vanillin + Ethyl Vanillin) | `co_dominant` | 0–24h | [0.143, 0.25] | ✗ | [0.0, 0.4] | ✓ |
| t4_04 | Single-Dominant Base Ambergris (Ambroxan 98% / EB 2%) | `single_dominant` | 0–24h | [0.0, 0.016] | ✓ | [0.0, 0.0] | ✓ |
| t4_05 | Single-Dominant Coumarin Base (Coumarin 95% / Vanillin 5%) | `single_dominant` | 0–24h | [0.004, 0.064] | ✓ | [0.0, 0.358] | ✓ |
| t4_06 | DPG-Diluted Co-Dominant Vanillin + Ethyl Vanillin | `co_dominant` | 0–24h | [0.2, 0.333] | ✓ | [0.0, 0.402] | ✓ |

## Model Gap Diagnostic: Physics vs. Perception Divergences (Strict ML)

| Tier | ID | Title | Layer 1 Physics | Layer 2 Perception | Component Max OAV & ODT (Strict ML / Emp) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Tier 1 | t1_03 | alpha-Pinene (60%) -> Ethyl Maltol (40%) | ov=N, t50=2.3302 | ov=Y, t50=0.769 | alpha-Pinene(maxOAV=8.8e+03, ODT=-4.27/emp=-4.10); Ethyl Maltol(maxOAV=63, ODT=-5.54/emp=-6.15) |
| Tier 1 | t1_04 | Hexyl Acetate (55%) -> Indole (45%) | ov=N, t50=4.031 | ov=Y, t50=1.8206 | Hexyl Acetate(maxOAV=6.1e+03, ODT=-4.70/emp=-4.70); Indole(maxOAV=4.1e+02, ODT=-5.56/emp=-6.30) |
| Tier 1 | t1_07 | cis-3-Hexenol (45%) -> Ethylene Brassylate (55%) | ov=N, t50=7.7906 | ov=Y, t50=2.9073 | cis-3-Hexenol(maxOAV=8.3e+03, ODT=-4.97/emp=-4.60); Ethylene Brassylate(maxOAV=37, ODT=-5.69/emp=-6.10) |
| Tier 1 | t1_08 | Octanal (40%) -> alpha-Santalol (60%) | ov=N, t50=8.8077 | ov=Y, t50=5.4997 | Octanal(maxOAV=1.6e+05, ODT=-6.04/emp=-6.20); alpha-Santalol(maxOAV=77, ODT=-5.28/emp=-5.40) |
| Tier 1 | t1_09 | d-Limonene (50%) -> Galaxolide (50%) | ov=N, t50=5.0433 | ov=Y, t50=1.7149 | d-Limonene(maxOAV=1.6e+03, ODT=-4.00/emp=-4.20); Galaxolide(maxOAV=21, ODT=-5.30/emp=-5.65) |
| Tier 1 | t1_11 | Mata/Teixeira Ethanol/Linalool/Vanillin Heart->Base | ov=N, t50=12.8931 | ov=Y, t50=4.5993 | Linalool(maxOAV=2.2e+02, ODT=-4.62/emp=-5.20); Vanillin(maxOAV=3.5, ODT=-5.61/emp=-6.20) |
| Tier 1 | t1_12 | Ethanol/Linalyl Acetate/Ambroxan on Skin (32C) | ov=N, t50=29.0612 | ov=Y, t50=8.897 | Linalyl Acetate(maxOAV=8e+02, ODT=-4.92/emp=-4.85); Ambroxan(maxOAV=38, ODT=-5.35/emp=-6.30) |
| Tier 1 | t1_16 | Benzaldehyde (55%) -> Piperonal (45%) | ov=N, t50=8.5223 | ov=Y, t50=4.6934 | Benzaldehyde(maxOAV=1.4e+04, ODT=-5.45/emp=-4.70); Piperonal(maxOAV=4.4e+02, ODT=-5.60/emp=-5.60) |
| Tier 1 | t1_17 | Nonanal (50%) -> Cashmeran (50%) | ov=N, t50=8.2945 | ov=Y, t50=7.0567 | Nonanal(maxOAV=6.9e+04, ODT=-6.12/emp=-6.12); Cashmeran(maxOAV=5.6e+02, ODT=-5.50/emp=-5.50) |
| Tier 1 | t1_18 | L-Menthol (50%) -> Cedrol (50%) | ov=N, t50=None | ov=Y, t50=26.9921 | L-Menthol(maxOAV=1.2e+03, ODT=-5.11/emp=-4.42); Cedrol(maxOAV=94, ODT=-5.26/emp=-4.60) |
| Tier 1 | t1_19 | Decanal (50%) -> Muscone (50%) | ov=N, t50=None | ov=Y, t50=19.2761 | Decanal(maxOAV=3.6e+04, ODT=-6.11/emp=-6.11); Muscone(maxOAV=26, ODT=-5.58/emp=-6.20) |
| Tier 1 | t1_20 | Benzyl Acetate (55%) -> Benzyl Salicylate (45%) | ov=N, t50=48.0 | ov=N, t50=None | Benzyl Acetate(maxOAV=2.8e+03, ODT=-4.96/emp=-4.60); Benzyl Salicylate(maxOAV=6.7, ODT=-5.17/emp=-5.20) |
| Tier 2 | t2_06 | Fruity Rose Cedar in TEC (Blotter 22C) | ord=N (TH=0.2527, HB=None) | ord=Y (TH=0.2524, HB=12.0519) | Ethyl Butyrate(maxOAV=9.6e+04, ODT=-5.47/emp=-5.00); Geraniol(maxOAV=5.1e+02, ODT=-4.87/emp=-5.40); Cedrol(maxOAV=47, ODT=-5.26/emp=-4.60) |
| Tier 2 | t2_07 | Aldehydic Spicy Vanilla in IPM (Skin 32C) | ord=N (TH=0.5678, HB=None) | ord=Y (TH=0.5077, HB=21.8278) | Octanal(maxOAV=6.5e+04, ODT=-6.04/emp=-6.20); Eugenol(maxOAV=1.8e+03, ODT=-5.61/emp=-5.50); Vanillin(maxOAV=17, ODT=-5.61/emp=-6.20) |
| Tier 3 | t3_temp_01 | Temp Law: d-Limonene (50%) -> Vanillin (50%) | PASS (15C:3.7144, 22C:2.0465, 32C:0.8797) | FAIL (15C:None, 22C:0.7155, 32C:0.3199) | d-Limonene(maxOAV=3.4e+03, ODT=-4.00/emp=-4.20); Vanillin(maxOAV=83, ODT=-5.61/emp=-6.20) |
| Tier 3 | t3_solv_01 | Solvent Law: d-Limonene/Vanillin (EtOH vs TEC) | PASS (80% Ethanol:0.4392, 70% Triethyl Citrate:4.0009) | FAIL (80% Ethanol:0.1525, 70% Triethyl Citrate:None) | d-Limonene(maxOAV=1.5e+03, ODT=-4.00/emp=-4.20); Vanillin(maxOAV=23, ODT=-5.61/emp=-6.20) |
| Tier 3 | t3_fix_01 | Fixative Trapping: d-Limonene(10)/Vanillin(10) in TEC [0/30/60%] | PASS (0%TC:0.4392, 30%TC:1.8, 60%TC:3.0593) | FAIL (0%TC:0.1525, 30%TC:0.3613, 60%TC:None) | d-Limonene(maxOAV=1.4e+03, ODT=-4.00/emp=-4.20); Vanillin(maxOAV=21, ODT=-5.61/emp=-6.20) |
