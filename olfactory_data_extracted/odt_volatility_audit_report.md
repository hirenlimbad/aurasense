# Olfactorian 650-Formula Audit: Stage 1 Volatility & Stage 3 ODT Sanity Check

- **Unique Resolved Pure Aroma Chemicals Audited:** 719
- **Runtime:** 432.2s
- **Full Audit Table:** [odt_volatility_audit.csv](file:///d-drive/research work/odour/olfactory_data_extracted/odt_volatility_audit.csv)

---

## 1. Stage 1 Evaporation Physics vs. Perfumer Pyramid (`Top < Middle < Base`)
- **Evaluated Chemicals** (`pyramid_votes >= 2`, `agreement >= 70%`): **N = 423** (`Top = 107`, `Middle = 188`, `Base = 128`)
- **Spearman ρ (`Pyramid Rank` vs `-log10 VP`):** **`0.6773`** (`p = 4.37e-58`)
- **Spearman ρ (`Pyramid Rank` vs `Blotter 22°C t_50`):** **`0.6868`** (`p = 2.56e-60`)
- **Spearman ρ (`Pyramid Rank` vs `Skin 32°C t_50`):** **`0.6472`** (`p = 1.41e-51`)
- **Mann-Whitney separation (Blotter `t_50`):** Top < Middle `p = 2.51e-23`, Middle < Base `p = 7.44e-18`

| Perfumer Tier | N | Median `log10(VP_mmHg)` | Median Blotter `22°C` `t_50` | Median Skin `32°C` `t_50` | Median MW |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Top** | 107 | `-0.47` | `2.7h` | `0.4h` | `154.2` |
| **Middle (Heart)** | 188 | `-1.90` | `65.1h` | `3.4h` | `181.2` |
| **Base** | 128 | `-2.88` | `272.1h` | `6.6h` | `220.3` |

### Stage 1 Volatility Outliers (`Base` with Blotter `t_50 < 4h`: 0 | `Top` with Blotter `t_50 > 48h`: 15)

**Perfumer Base Notes Predicted Too Fast (`t_50_blotter < 4h`):**
| Name | CAS | Formulas | MW | `log10(VP)` | Blotter `t_50` | Skin `t_50` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |

**Perfumer Top Notes Predicted Too Slow (`t_50_blotter > 48h`):**
| Name | CAS | Formulas | MW | `log10(VP)` | Blotter `t_50` | Skin `t_50` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Borneol | 507-70-0 | 5 | 154.2 | -2.60 | 697.8h | 2.9h |
| Mandaril | 134769-33-8 | 3 | 191.3 | -2.68 | 217.2h | 5.0h |
| Dimethyl Anthranilate | 85-91-6 | 14 | 165.2 | -1.98 | 184.1h | 3.2h |
| DIPG | 112-43-6 | 64 | 170.3 | -2.19 | 143.9h | 3.5h |
| Cassie 10 | 81783-01-9 | 3 | 209.3 | -2.33 | 118.2h | 6.0h |
| Pharaone 10% | 313973-37-4 | 9 | 192.3 | -2.13 | 96.0h | 4.6h |
| Nopyl Acetate | 128-51-8 | 8 | 208.3 | -2.18 | 91.6h | 5.7h |
| Precyclemone B | 52474-60-9 | 28 | 206.3 | -2.68 | 91.3h | 5.9h |
| Lemonile | 61792-11-8 | 4 | 163.3 | -2.15 | 79.3h | 3.0h |
| Myrac Aldehyde | 37677-14-8 | 4 | 192.3 | -2.48 | 73.5h | 4.8h |
| Butyric Acid 10% | 107-92-6 | 2 | 88.1 | 0.22 | 63.4h | 0.4h |
| Methyl Heptine Carbonate 10% | 68555-60-2 | 10 | 210.3 | -1.84 | 61.1h | 5.2h |
| Cyclogalbanate | 68901-15-5 | 5 | 198.3 | -1.72 | 54.1h | 4.1h |
| Rosalva | 13019-22-2 | 4 | 156.3 | -1.68 | 49.5h | 2.4h |
| Isobutiryc Acid 10% | 79-31-2 | 5 | 88.1 | 0.33 | 48.5h | 0.3h |

---

## 2. Stage 3 ODT vs. Real Perfumer Median Dosage (`formula_count >= 3`, N = 409)
- **Strict ML ODT vs `log10(median_ppt)`** (excluding 0 ML-flagged non-odorants): Pearson **`r = 0.1103`** (`p = 2.57e-02`), Spearman **`ρ = 0.2266`** (`p = 3.69e-06`)
- **Production ODT vs `log10(median_ppt)`**: Pearson **`r = 0.1776`** (`p = 3.06e-04`), Spearman **`ρ = 0.2465`** (`p = 4.46e-07`)
- **Fitted dosage-to-ODT relation:** `expected_ODT = 0.296 * log10(median_ppt) + (-5.475)`
- **Active Perfumery Chemicals Falsely Flagged Non-Odorant by Strict ML (`ODT >= 4.0`):** **0 / 409** (0.0%)

### Top 15 Over-Potent ODT Outliers (High Perfumer Dosage, Ultra-Low Predicted ODT -> Formula Hijack Risk)
| Name | CAS | Formulas | Median ppt | Prod ODT | ML ODT | Expected ODT | Residual (dec) | Empirical? |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Geosmin | 23333-91-7 | 13 | 0.23 | -8.50 | -5.01 | -5.66 | **-2.84** | Yes |
| 1-Octen-3-one | 4312-99-6 | 3 | 0.01 | -7.50 | -5.59 | -6.12 | **-1.38** | Yes |
| Ribes Mercaptan 1% | 38462-22-5 | 7 | 0.10 | -7.01 | -7.01 | -5.77 | **-1.24** | ML |
| Ambroxan | 6790-58-5 | 95 | 22.94 | -6.30 | -5.45 | -5.07 | **-1.23** | Yes |
| Ethyl Vanillin | 121-32-4 | 68 | 28.81 | -6.25 | -6.10 | -5.04 | **-1.21** | Yes |
| Ethylene Brassylate | 105-95-3 | 101 | 76.17 | -6.10 | -5.70 | -4.92 | **-1.18** | Yes |
| Milk Lactone | nan | 7 | 2.01 | -6.57 | -6.57 | -5.38 | **-1.18** | ML |
| Vanillin | 121-33-5 | 156 | 20.39 | -6.20 | -5.96 | -5.09 | **-1.11** | Yes |
| Indolene | 68527-79-7 | 4 | 9.04 | -6.30 | 1.46 | -5.19 | **-1.11** | Yes |
| Para-Cresol | 106-44-5 | 7 | 1.01 | -6.57 | -6.57 | -5.47 | **-1.10** | ML |
| Muscone | 541-91-3 | 9 | 17.00 | -6.20 | -5.69 | -5.11 | **-1.09** | Yes |
| Indolene 50 | 68908-82-7 | 4 | 7.01 | -6.30 | 1.66 | -5.22 | **-1.08** | Yes |
| Phenyl Acetic Acid | 103-82-2 | 14 | 7.61 | -6.28 | -6.28 | -5.21 | **-1.07** | ML |
| Damascenone | 23696-85-7 | 51 | 1.00 | -6.50 | -5.71 | -5.47 | **-1.02** | Yes |
| Iso E Super | 54464-57-2 | 195 | 147.82 | -5.80 | -5.28 | -4.83 | **-0.97** | Yes |

### Top 15 Under-Potent ODT Outliers (Trace Perfumer Dosage, High Predicted ODT -> Risk of Going Silent)
| Name | CAS | Formulas | Median ppt | Prod ODT | ML ODT | Expected ODT | Residual (dec) | Empirical? |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Sea Resorcylate | 33662-58-7 | 3 | 0.181 | 1.72 | 1.72 | -5.70 | **+7.42** | ML |
| Vertisone | 68738-99-8 | 3 | 2.349 | 1.78 | 1.78 | -5.37 | **+7.14** | ML |
| Evernyl | 4707-47-5 | 75 | 7.320 | 1.76 | 1.76 | -5.22 | **+6.97** | ML |
| Cinnamalva | 94386-48-8 | 6 | 2.599 | 1.55 | 1.55 | -5.35 | **+6.90** | ML |
| Dipropylene Glycol | 25265-71-8 | 127 | 196.857 | 2.00 | 1.12 | -4.79 | **+6.79** | Yes |
| Para-anisaldehyde | 14735-72-9 | 20 | 19.788 | 1.49 | 1.49 | -5.09 | **+6.58** | ML |
| Cognac Green - Romania | 8016-21-5 | 3 | 5.141 | 1.24 | 1.24 | -5.26 | **+6.51** | ML |
| Okoumal (Givaudan) | 131812-51-6 | 11 | 25.641 | 1.07 | 1.07 | -5.06 | **+6.13** | ML |
| Diethyl Phthalate (DEP) | 84-66-2 | 6 | 150.000 | 1.00 | -5.26 | -4.83 | **+5.83** | Yes |
| Isopropyl Myristate | 110-27-0 | 12 | 154.570 | 1.00 | -5.59 | -4.83 | **+5.83** | Yes |
| Triethyl Citrate | 77-93-0 | 28 | 300.000 | 1.00 | 1.72 | -4.74 | **+5.74** | Yes |
| Di Acetal | 534-15-6 | 3 | 0.299 | -4.43 | -4.43 | -5.63 | **+1.20** | ML |
| Ethyl Acetate | 141-78-6 | 13 | 13.613 | -3.94 | -3.94 | -5.14 | **+1.20** | ML |
| Terpinolene | 586-62-9 | 8 | 10.130 | -4.02 | -4.02 | -5.18 | **+1.15** | ML |
| Carene 3 Delta | 13466-78-9 | 3 | 50.813 | -3.90 | -3.90 | -4.97 | **+1.07** | ML |
