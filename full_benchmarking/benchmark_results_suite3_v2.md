# AuraSense Benchmark Report: Suite 3 v2.1 (Upgraded Dual-Layer Crossover Phase)

- **Runtime:** 290.60s (CPU, Dense 26-point log grid `[0.0..48.0]h`, continuous `[t_onset(30%), t_50(50%), t_complete(70%)]` phase interpolation)
- **Upgrades in v2.1:** Expanded Tier 1 to **25 pairs** (20 `high_contrast` + 5 `subtle_adjacent`) with tighter ~1-decade reference bands, **Rank Spearman $\rho(t_{50}, \text{TGSC}_A)$ + p-value**, **Fixed-Clock vs. Self-Phase semantics**, **Fixed-Base Ratio + Fixative Trapping** comparative physics laws, and **Physics-vs-Perception divergence diagnostics**.

## Executive Summary (Physics vs. Perception | Strict ML vs. Production)

| Tier & Metric | Strict ML — Layer 1 (Physics) | Strict ML — Layer 2 (Perception) | Production — Layer 1 (Physics) | Production — Layer 2 (Perception) |
| :--- | ---: | ---: | ---: | ---: |
| **Tier 1 (`N=25`): Rank Spearman $\rho(t_{50}, \text{TGSC}_A)$** | **0.7498** ($p=5.89e-05$) | **0.4612** ($p=0.0233$) | **0.7521** ($p=5.43e-05$) | **0.5762** ($p=0.0032$) |
| **Tier 1 (`N=25`): Flip Rate** | 22/25 (88.0%) | 24/25 (96.0%) | 22/25 (88.0%) | 24/25 (96.0%) |
| **Tier 1 (`N=25`): Phase Overlap (`~1 dec` band)** | 13/25 (52.0%) | 24/25 (96.0%) | 13/25 (52.0%) | 24/25 (96.0%) |
| **Tier 1 (`N=25`): Midpoint `t_50` in Band** | 8/25 (32.0%) | 14/25 (56.0%) | 8/25 (32.0%) | 15/25 (60.0%) |
| **Tier 1: Mean Log10 IoU / Median Band Err** | 0.088 / 0.0529 | 0.365 / 0.0 | 0.089 / 0.0529 | 0.446 / 0.0 |
| **Tier 1: Self-Phase vs. Fixed-Clock Semantics** | — | Self **24/25** / Fixed **24/25** | — | Self **22/25** / Fixed **23/25** |
| **Tier 2 (`N=8`): Full Ordered Pyramid (`T→H→B`)** | **6/8 (75.0%)** | **6/8 (75.0%)** | **6/8 (75.0%)** | **7/8 (87.5%)** |
| **Tier 2 (`N=8`): Self vs. Fixed All-3 Semantics** | — | Self **6/8** / Fixed **7/8** | — | Self **6/8** / Fixed **7/8** |
| **Tier 3 (`N=15`): Comparative Physics Laws** | **15/15 (100.0%)** | **15/15 (100.0%)** | **15/15 (100.0%)** | **15/15 (100.0%)** |
| **Tier 4 (`N=6`): Negative Controls** | **4/6 (66.7%)** | **6/6 (100.0%)** | **6/6 (100.0%)** | **6/6 (100.0%)** |

## Tier 1 Subtype Breakdown (`high_contrast` vs `subtle_adjacent`, Strict ML)

| Subtype | N | Phys Flip | Phys Ov | Phys Spearman $\rho$ | Perc Flip | Perc Ov | Perc `t_50` In-Band | Perc Spearman $\rho$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `high_contrast` | 20 | 17/20 | 9/20 | 0.6597 | 20/20 | 20/20 | 13/20 | 0.7664 |
| `subtle_adjacent` | 5 | 5/5 | 4/5 | -0.1581 | 4/5 | 4/5 | 1/5 | -0.3162 |

## Tier 3 Comparative Laws Breakdown (Strict ML vs Production Perception)

| Law Type | N | Strict ML Physics | Strict ML Perception | Production Perception |
| :--- | ---: | ---: | ---: | ---: |
| `ratio_monotonic` | 4 | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) |
| `temp_monotonic` | 4 | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) |
| `solvent_matrix` | 4 | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) |
| `fixative_trapping` | 3 | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) |

## Tier 1 Details: 25 Pairs (Strict ML)

| ID | Subtype | Title | Ref Band | Phys `[on–50–cmp]` | Phys Ov | Perc `[on–50–cmp]` | Perc Ov | Self A/B | Fixed A/B |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| t1_01 | `high_contrast` | Ethyl Butyrate (50%) -> Coumarin (50%) | [0.05, 0.8]h | [0.71–**0.81**–0.94]h | ✓ | [0.34–**0.57**–0.77]h | ✓ | ✓ | ✓/✓ |
| t1_02 | `high_contrast` | Isoamyl Acetate (60%) -> Guaiacol (40%) | [0.1, 1.5]h | [0.68–**0.79**–0.9]h | ✓ | [0.005–**0.38**–0.82]h | ✓ | ✓ | ✓/✓ |
| t1_03 | `high_contrast` | alpha-Pinene (60%) -> Ethyl Maltol (40%) | [0.15, 1.8]h | [1.9–**2.2**–2.6]h | ✗ | [0.005–**0.85**–1.6]h | ✓ | ✓ | ✓/✓ |
| t1_04 | `high_contrast` | Hexyl Acetate (55%) -> Indole (45%) | [0.2, 2.5]h | [3.2–**3.8**–4.4]h | ✗ | [0.005–**1.8**–3.8]h | ✓ | ✓ | ✓/✓ |
| t1_05 | `high_contrast` | d-Limonene (60%) -> Vanillin (40%) | [0.3, 3.0]h | [2–**2.2**–2.5]h | ✓ | [0.005–**1.3**–1.5]h | ✓ | ✓ | ✓/✓ |
| t1_06 | `high_contrast` | Eucalyptol (55%) -> Patchoulol (45%) | [0.3, 3.0]h | [2.8–**3.3**–4]h | ✓ | [0.71–**2.1**–3.4]h | ✓ | ✓ | ✓/✓ |
| t1_07 | `high_contrast` | cis-3-Hexenol (45%) -> Ethylene Brassylate (55%) | [0.3, 3.5]h | [18–**22**–25]h | ✗ | [1.7–**6.9**–11]h | ✓ | ✓ | ✓/✓ |
| t1_08 | `high_contrast` | Octanal (40%) -> alpha-Santalol (60%) | [0.5, 5.0]h | [11–**13**–16]h | ✗ | [2.5–**6.6**–12]h | ✓ | ✓ | ✓/✓ |
| t1_09 | `high_contrast` | d-Limonene (50%) -> Galaxolide (50%) | [0.3, 3.5]h | [11–**13**–16]h | ✗ | [0.016–**4**–7.5]h | ✓ | ✓ | ✓/✓ |
| t1_10 | `high_contrast` | Mata/Teixeira Ethanol/Limonene/Geraniol Archetype | [0.05, 0.8]h | [0.43–**0.53**–0.62]h | ✓ | [0.035–**0.22**–0.5]h | ✓ | ✓ | ✓/✓ |
| t1_11 | `high_contrast` | Mata/Teixeira Ethanol/Linalool/Vanillin Heart->Base | [0.8, 10.0]h | [11–**13**–15]h | ✗ | [0.065–**4.2**–9.4]h | ✓ | ✓ | ✓/✓ |
| t1_12 | `high_contrast` | Ethanol/Linalyl Acetate/Ambroxan on Skin (32C) | [1.0, 10.0]h | [6.1–**7.5**–9]h | ✓ | [0.005–**2.9**–7.2]h | ✓ | ✓ | ✓/✓ |
| t1_13 | `high_contrast` | Ethyl Acetate (50%) -> Muscone (50%) | [0.02, 0.4]h | [0.27–**0.31**–0.37]h | ✓ | [0.055–**0.13**–0.2]h | ✓ | ✓ | ✓/✓ |
| t1_14 | `high_contrast` | Hexanal (55%) -> gamma-Undecalactone (45%) | [0.05, 0.8]h | [1.1–**1.2**–1.4]h | ✗ | [0.53–**1.1**–1.9]h | ✓ | ✓ | ✓/✓ |
| t1_15 | `high_contrast` | Myrcene (50%) -> Cinnamaldehyde (50%) | [0.2, 2.5]h | [1.2–**1.4**–1.6]h | ✓ | [0.005–**0.72**–1.7]h | ✓ | ✓ | ✓/✓ |
| t1_16 | `high_contrast` | Benzaldehyde (55%) -> Piperonal (45%) | [0.2, 2.5]h | [9.3–**11**–13]h | ✗ | [0.24–**5.7**–12]h | ✓ | ✗ | ✗/✓ |
| t1_17 | `high_contrast` | Nonanal (50%) -> Cashmeran (50%) | [0.5, 6.0]h | [5.5–**7**–8.5]h | ✓ | [0.33–**5.6**–14]h | ✓ | ✓ | ✓/✓ |
| t1_18 | `high_contrast` | L-Menthol (50%) -> Cedrol (50%) | [0.5, 8.0]h | None (`wB:0.1004->0.3712`) | ✗ | [0.005–**11**–47]h | ✓ | ✓ | ✓/✓ |
| t1_19 | `high_contrast` | Decanal (50%) -> Muscone (50%) | [1.0, 12.0]h | None (`wB:0.0017->0.1104`) | ✗ | [3.4–**16**–39]h | ✓ | ✓ | ✓/✓ |
| t1_20 | `high_contrast` | Benzyl Acetate (55%) -> Benzyl Salicylate (45%) | [1.0, 15.0]h | None (`wB:0.0009->0.0824`) | ✗ | [3.6–**15**–28]h | ✓ | ✓ | ✓/✓ |
| t1_21 | `subtle_adjacent` | Ethanol/Linalool/Geraniol Subtle Floral Shift | [0.8, 12.0]h | [4–**7.3**–9.8]h | ✓ | [0.005–**0.17**–11]h | ✓ | ✓ | ✓/✓ |
| t1_22 | `subtle_adjacent` | Ethanol/Citral/Eugenol Citrus->Spicy Shift | [1.0, 15.0]h | [0.005–**16**–27]h | ✓ | None (`wB:0.6398->1.0`) | ✗ | ✓ | ✓/✓ |
| t1_23 | `subtle_adjacent` | Ethanol/2-Phenylethanol/Beta-Ionone Rose->Violet | [1.0, 18.0]h | [0.005–**21**–30]h | ✓ | [0.005–**22**–39]h | ✓ | ✓ | ✓/✓ |
| t1_24 | `subtle_adjacent` | Ethanol/Linalool/gamma-Undecalactone Floral->Peach | [0.8, 12.0]h | [16–**21**–25]h | ✗ | [0.005–**7.2**–21]h | ✓ | ✓ | ✓/✓ |
| t1_25 | `subtle_adjacent` | Ethanol/Beta-Caryophyllene/Cashmeran Woody Drydown | [2.0, 28.0]h | [0.072–**14**–22]h | ✓ | [0.01–**0.026**–28]h | ✓ | ✓ | ✓/✓ |

## Tier 2 Details: Multi-Component Top → Heart → Base Pyramids (Strict ML)

| ID | Sequence (`T → H → B`) | Phys `T→H` | Phys `H→B` | Phys Ord | Perc `T→H` | Perc `H→B` | Perc Ord | Sem Self | Sem Fixed `T/H/B` |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| t2_01 | d-Limonene → Linalool → Ambroxan | [0.53–**0.75**–0.95]h | [7.4–**8.4**–9.5]h | ✓ | [0.045–**0.33**–0.99]h | [0.005–**3.8**–6.5]h | ✓ | ✓ | ✓/✓/✓ |
| t2_02 | d-Limonene → Linalool → Vanillin | [0.03–**0.052**–0.067]h | [1.4–**1.6**–1.8]h | ✓ | [0.006–**0.021**–0.071]h | [0.0051–**0.0097**–1.4]h | ✗ | ✗ | ✓/✓/✓ |
| t2_03 | d-Limonene → Linalool → Geraniol | [0.32–**0.4**–0.48]h | [2.5–**3.8**–5.1]h | ✓ | [0.037–**0.28**–0.5]h | [0.005–**1**–5.3]h | ✓ | ✓ | ✓/✓/✓ |
| t2_04 | cis-3-Hexenol → Benzyl Acetate → Ethylene Brassylate | [0.15–**2.3**–4.3]h | [36–**42**–48+]h | ✓ | [0.005–**2.9**–7.6]h | [3.5–**9.5**–17]h | ✓ | ✓ | ✓/✓/✓ |
| t2_05 | alpha-Pinene → Linalool → Coumarin | [0.17–**0.21**–0.25]h | [7.2–**8.1**–9.1]h | ✓ | [0.046–**0.16**–0.28]h | [0.005–**4.3**–7.3]h | ✓ | ✓ | ✓/✓/✓ |
| t2_06 | Ethyl Butyrate → Geraniol → Cedrol | [0.59–**0.73**–0.88]h | None (`wB:0.248->0.2953`) | ✗ | [0.21–**0.64**–1]h | [0.023–**7.3**–48+]h | ✓ | ✓ | ✓/✓/✓ |
| t2_07 | Octanal → Eugenol → Vanillin | [0.63–**0.9**–1.2]h | None (`wB:0.0201->0.0`) | ✗ | [0.005–**0.76**–2.3]h | None (`wB:0.2857->0.0`) | ✗ | ✗ | ✓/✓/✗ |
| t2_08 | Eucalyptol → 2-Phenylethanol → alpha-Santalol | [0.053–**0.088**–0.12]h | [3.7–**4.4**–5.2]h | ✓ | [0.0053–**0.022**–0.14]h | [1–**3**–5]h | ✓ | ✓ | ✓/✓/✓ |

## Tier 3 Details: Objective Comparative Laws (Strict ML)

| ID | Title | Phys `t_50` Values | Phys Pass | Perc `t_50` Values | Perc Pass |
| :--- | :--- | :--- | :---: | :--- | :---: |
| t3_ratio_01 | Fixed-Base Ratio Law: d-Limonene [2/8/20%] + 5% Vanillin in EtOH | 2%A:0.29, 8%A:0.41, 20%A:0.61 | ✓ | 2%A:0.12, 8%A:0.23, 20%A:0.37 | ✓ |
| t3_ratio_02 | Fixed-Base Ratio Law: Ethyl Butyrate [2/8/20%] + 5% Coumarin in EtOH | 2%A:0.14, 8%A:0.15, 20%A:0.17 | ✓ | 2%A:0.11, 8%A:0.12, 20%A:0.13 | ✓ |
| t3_ratio_03 | Fixed-Base Ratio Law: cis-3-Hexenol [2/8/20%] + 5% Ethylene Brassylate in EtOH | 2%A:3.08, 8%A:3.72, 20%A:4.31 | ✓ | 2%A:1.25, 8%A:1.66, 20%A:2.07 | ✓ |
| t3_ratio_04 | Fixed-Base Ratio Law: Eucalyptol [2/8/20%] + 5% Cedrol in EtOH | 2%A:0.41, 8%A:0.56, 20%A:0.75 | ✓ | 2%A:0.27, 8%A:0.41, 20%A:0.57 | ✓ |
| t3_temp_01 | Temp Law: d-Limonene (50%) -> Vanillin (50%) | 15C:4.21, 22C:2.35, 32C:1.13 | ✓ | 15C:1.96, 22C:1.18, 32C:0.57 | ✓ |
| t3_temp_02 | Temp Law: Eucalyptol (50%) -> Patchoulol (50%) | 15C:6.27, 22C:3.59, 32C:1.64 | ✓ | 15C:3.45, 22C:2.14, 32C:1.11 | ✓ |
| t3_temp_03 | Temp Law: alpha-Pinene (50%) -> Ethyl Maltol (50%) | 15C:4.44, 22C:2.65, 32C:1.26 | ✓ | 15C:1.52, 22C:0.91, 32C:0.44 | ✓ |
| t3_temp_04 | Temp Law: EtOH/Limonene/Ambroxan | 15C:5.26, 22C:2.93, 32C:1.36 | ✓ | 15C:1.59, 22C:0.95, 32C:0.46 | ✓ |
| t3_solv_01 | Solvent Law: d-Limonene/Vanillin (EtOH vs TEC) | 80% Ethanol:0.55, 70% Triethyl Citrate:6.1 | ✓ | 80% Ethanol:0.27, 70% Triethyl Citrate:1.8 | ✓ |
| t3_solv_02 | Solvent Law: cis-3-Hexenol/Ethylene Brassylate (EtOH vs DPG) | 80% Ethanol:5.28, 70% Dipropylene Glycol:21.71 | ✓ | 80% Ethanol:2.19, 70% Dipropylene Glycol:6.23 | ✓ |
| t3_solv_03 | Solvent Law: Ethyl Butyrate/Coumarin (EtOH vs IPM) | 80% Ethanol:0.21, 70% Isopropyl Myristate:1.7 | ✓ | 80% Ethanol:0.16, 70% Isopropyl Myristate:1.11 | ✓ |
| t3_solv_04 | Solvent Law: alpha-Pinene/Cedrol (EtOH vs DPG) | 80% Ethanol:0.33, 70% Dipropylene Glycol:0.37 | ✓ | 80% Ethanol:0.2, 70% Dipropylene Glycol:0.22 | ✓ |
| t3_fix_01 | Fixative Trapping: d-Limonene(10)/Vanillin(10) in TEC [0/30/60%] | 0%TC:0.55, 30%TC:2.96, 60%TC:5.53 | ✓ | 0%TC:0.27, 30%TC:0.93, 60%TC:1.51 | ✓ |
| t3_fix_02 | Fixative Trapping: cis-3-Hexenol(10)/Ethylene Brassylate(10) in DPG [0/30/60%] | 0%DG:5.28, 30%DG:11.68, 60%DG:16.96 | ✓ | 0%DG:2.19, 30%DG:4.03, 60%DG:5.38 | ✓ |
| t3_fix_03 | Fixative Trapping: Ethyl Butyrate(10)/Coumarin(10) in IPM [0/30/60%] | 0%IM:0.21, 30%IM:0.87, 60%IM:1.47 | ✓ | 0%IM:0.16, 30%IM:0.6, 60%IM:0.98 | ✓ |

## Tier 4 Details: Valid Negative Controls (Strict ML)

| ID | Title | Type | Eval Window | Phys `wB` Range | Phys Pass | Perc `wB` Range | Perc Pass |
| :--- | :--- | :--- | ---: | :--- | :---: | :--- | :---: |
| t4_01 | Co-Dominant Rose Alcohols (Geraniol + Citronellol) | `co_dominant` | 0–12h | [0.524, 0.536] | ✓ | [0.5, 0.505] | ✓ |
| t4_02 | Co-Dominant Monoterpenes within 1h Lifespan | `co_dominant` | 0–1h | [0.48, 0.5] | ✓ | [0.479, 0.488] | ✓ |
| t4_03 | Co-Dominant Vanilla Phenols (Vanillin + Ethyl Vanillin) | `co_dominant` | 0–24h | [0.148, 0.172] | ✗ | [0.365, 0.491] | ✓ |
| t4_04 | Single-Dominant Base Ambergris (Ambroxan 98% / EB 2%) | `single_dominant` | 0–24h | [0.0, 0.0] | ✓ | [0.0, 0.0] | ✓ |
| t4_05 | Single-Dominant Coumarin Base (Coumarin 95% / Vanillin 5%) | `single_dominant` | 0–24h | [0.065, 0.088] | ✓ | [0.378, 0.455] | ✓ |
| t4_06 | DPG-Diluted Co-Dominant Vanillin + Ethyl Vanillin | `co_dominant` | 0–24h | [0.167, 0.175] | ✗ | [0.362, 0.514] | ✓ |

## Model Gap Diagnostic: Physics vs. Perception Divergences (Strict ML)

| Tier | ID | Title | Layer 1 Physics | Layer 2 Perception | Component Max OAV & ODT (Strict ML / Emp) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Tier 1 | t1_03 | alpha-Pinene (60%) -> Ethyl Maltol (40%) | ov=N, t50=2.2264 | ov=Y, t50=0.8473 | alpha-Pinene(maxOAV=5.2e+03, ODT=-4.40/emp=-4.10); Ethyl Maltol(maxOAV=2.9e+02, ODT=-5.61/emp=-6.15) |
| Tier 1 | t1_04 | Hexyl Acetate (55%) -> Indole (45%) | ov=N, t50=3.8399 | ov=Y, t50=1.7514 | Hexyl Acetate(maxOAV=4.3e+03, ODT=-4.74/emp=-4.74); Indole(maxOAV=4.2e+02, ODT=-5.59/emp=-6.30) |
| Tier 1 | t1_07 | cis-3-Hexenol (45%) -> Ethylene Brassylate (55%) | ov=N, t50=21.6411 | ov=Y, t50=6.9223 | cis-3-Hexenol(maxOAV=5.1e+03, ODT=-5.12/emp=-4.60); Ethylene Brassylate(maxOAV=16, ODT=-5.69/emp=-6.10) |
| Tier 1 | t1_08 | Octanal (40%) -> alpha-Santalol (60%) | ov=N, t50=13.2591 | ov=Y, t50=6.5872 | Octanal(maxOAV=3.6e+04, ODT=-5.97/emp=-6.20); alpha-Santalol(maxOAV=71, ODT=-5.32/emp=-5.40) |
| Tier 1 | t1_09 | d-Limonene (50%) -> Galaxolide (50%) | ov=N, t50=13.4818 | ov=Y, t50=3.9877 | d-Limonene(maxOAV=8.1e+02, ODT=-4.13/emp=-4.20); Galaxolide(maxOAV=21, ODT=-5.31/emp=-5.65) |
| Tier 1 | t1_11 | Mata/Teixeira Ethanol/Linalool/Vanillin Heart->Base | ov=N, t50=12.7999 | ov=Y, t50=4.2144 | Linalool(maxOAV=96, ODT=-4.60/emp=-5.20); Vanillin(maxOAV=20, ODT=-5.58/emp=-6.20) |
| Tier 1 | t1_14 | Hexanal (55%) -> gamma-Undecalactone (45%) | ov=N, t50=1.2286 | ov=Y, t50=1.134 | Hexanal(maxOAV=2.7e+05, ODT=-5.81/emp=-5.81); gamma-Undecalactone(maxOAV=39, ODT=-5.35/emp=-5.65) |
| Tier 1 | t1_16 | Benzaldehyde (55%) -> Piperonal (45%) | ov=N, t50=11.125 | ov=Y, t50=5.7053 | Benzaldehyde(maxOAV=6.2e+03, ODT=-5.46/emp=-4.70); Piperonal(maxOAV=3.5e+02, ODT=-5.51/emp=-5.51) |
| Tier 1 | t1_18 | L-Menthol (50%) -> Cedrol (50%) | ov=N, t50=None | ov=Y, t50=10.7894 | L-Menthol(maxOAV=7.7e+02, ODT=-5.08/emp=-4.42); Cedrol(maxOAV=2.4e+02, ODT=-5.21/emp=-4.60) |
| Tier 1 | t1_19 | Decanal (50%) -> Muscone (50%) | ov=N, t50=None | ov=Y, t50=15.5709 | Decanal(maxOAV=9.8e+03, ODT=-6.08/emp=-6.08); Muscone(maxOAV=45, ODT=-5.65/emp=-6.20) |
| Tier 1 | t1_20 | Benzyl Acetate (55%) -> Benzyl Salicylate (45%) | ov=N, t50=None | ov=Y, t50=14.5648 | Benzyl Acetate(maxOAV=1.4e+03, ODT=-4.99/emp=-4.60); Benzyl Salicylate(maxOAV=20, ODT=-5.21/emp=-5.20) |
| Tier 1 | t1_22 | Ethanol/Citral/Eugenol Citrus->Spicy Shift | ov=Y, t50=16.4519 | ov=N, t50=None | Citral(maxOAV=1.2e+02, ODT=-5.35/emp=-5.00); Eugenol(maxOAV=7.1e+02, ODT=-5.71/emp=-5.50) |
| Tier 1 | t1_24 | Ethanol/Linalool/gamma-Undecalactone Floral->Peach | ov=N, t50=20.7002 | ov=Y, t50=7.2427 | Linalool(maxOAV=76, ODT=-4.60/emp=-5.20); gamma-Undecalactone(maxOAV=27, ODT=-5.35/emp=-5.65) |
| Tier 2 | t2_02 | Citrus Floral Vanilla EDP (Skin 32C) | ord=Y (TH=0.0518, HB=1.5596) | ord=N (TH=0.0206, HB=0.0097) | d-Limonene(maxOAV=2.6e+03, ODT=-4.13/emp=-4.20); Linalool(maxOAV=1.2e+03, ODT=-4.60/emp=-5.20); Vanillin(maxOAV=2.8e+02, ODT=-5.58/emp=-6.20) |
| Tier 2 | t2_06 | Fruity Rose Cedar in TEC (Blotter 22C) | ord=N (TH=0.7347, HB=None) | ord=Y (TH=0.6377, HB=7.2528) | Ethyl Butyrate(maxOAV=3.5e+04, ODT=-5.37/emp=-5.00); Geraniol(maxOAV=2.9e+02, ODT=-5.02/emp=-5.40); Cedrol(maxOAV=34, ODT=-5.21/emp=-4.60) |
