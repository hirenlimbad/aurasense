# Olfactorian Real-World Stress Test & Human Accord Benchmark Report

- **Formulas Tested (`>=90%` pure-chemical SMILES coverage):** **281** (100% pure-chemical subset: **85**; runtime errors: **0**)
- **Runtime:** 582.6s (both `skin 32 °C` and `blotter 22 °C` full UI pipeline)
- **Raw Results JSON:** [olfactorian_benchmark_results.json](file:///d-drive/research work/odour/olfactory_data_extracted/olfactorian_benchmark_results.json)

---

## 1. Non-Circular Human-Title Accord Recognition (Title Ground Truth Only)
*(Evaluated strictly against olfactory families explicitly named by the human perfumer in the formula title — never using Olfactorian's auto-computed `odor_profile`.)*

| Subset | N | Skin `32°C` Top-1 Phase Hit | Skin `32°C` Broad Conformal Hit | Blotter `22°C` Top-1 Phase Hit | Blotter `22°C` Broad Conformal Hit |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **All Titled Formulas** | 199 | **161/199 (80.9%)** | **185/199 (93.0%)** | 163/199 (81.9%) | 183/199 (92.0%) |
| **Named Accords (`Accord` in title)** | 106 | **93/106 (87.7%)** | **102/106 (96.2%)** | 93/106 (87.7%) | 101/106 (95.3%) |
| **100% Pure-Chemical Titled Subset** | 65 | **60/65 (92.3%)** | **63/65 (96.9%)** | 59/65 (90.8%) | 62/65 (95.4%) |

---

## 2. Real-World Stress-Test & Segmentation Health (`N = 281`)

| Health Check | Result | Notes |
| :--- | ---: | :--- |
| **Runtime Crash-Free Rate** | **281/281 (100.0%)** | Full Stage 1 -> 2 -> 3 -> UI grouping |
| **Skin `32°C` Faster/Lower Residual than Blotter `22°C`** | **263/281 (93.6%)** | Physical substrate/temperature ordering |
| **Skin Active Phase Distribution** | `{1: 50, 2: 91, 3: 140}` | 0=sub-thresh, 1=steady, 2=Top+Base, 3=Top+Heart+Base |
| **Blotter Active Phase Distribution** | `{1: 111, 2: 84, 3: 86}` | 0=sub-thresh, 1=steady, 2=Top+Base, 3=Top+Heart+Base |
| **OAV Explosions (`oav_eff > 1e6`)** | **0 (0.0%)** | Top offenders: `[]` |
| **Trace-Ingredient Hijacks (`<1%` wt -> `>=70%` occ @ `>=2h`)** | **5 (1.8%)** | Top offenders: `[('Iso E Super', 2), ('Aldehyde C-12 Lauric Dodecanal', 1), ('Geraniol', 1), ('Aldehyde C-14', 1)]` |
| **Zero-Width Tail Phases (`at 24h`)** | **0 (0.0%)** | UI grouping edge cases |
| **Premature Fade (`<1h`) / All Sub-Threshold** | **0 / 0** | Formulas fading very quickly or completely silent |

---

## 3. Sample Named Accord Misses on Skin `32°C` (Top 20 for Debugging)
| Formula | Expected (Title) | Predicted Skin Phases | Broad Hit? |
| :--- | :--- | :--- | :---: |
| Fig of Tihany Accord | Fruity | Floral + Green Herbal (0–20m) -> Gourmand + Floral (20m–12h) -> Woody + Floral (Jasmine) (12h–24h) | ✓ |
| Black Tea Accord | Green | Citrus + Rose (0–4h) -> Floral + Rose (Damask Rose) (4h–16h) -> Floral (Muguet / Lily) (16h–24h) | ✓ |
| Honey Accord | Gourmand | Floral (Muguet / Lily, Jasmine) (0–12h) -> Woody (Amberwood / Cashmere, Vetiver) (12h–24h) | ✗ |
| Chai Accord | Spicy | Rose (Damask Rose) + Floral (0–12h) -> Balsamic / Amber (12h–24h) | ✓ |
| Sea Salt Accord | Marine | Floral + Woody (0–12h) -> Balsamic Amber + Floral (12h–24h) | ✓ |
| Fig Accord | Fruity | Green Herbal + Floral (0–45m) -> Floral + Woody (45m–16h) -> Musky (Clean White Musk) + Woody (16h–24h) | ✓ |
| Cardamom Accord | Spicy | Green Herbal + Citrus (0–30m) -> Citrus + Floral (30m–6h) -> Rose (Damask Rose) + Floral (6h–24h) -> Faded (Sub-threshold) (24h–24h) | ✗ |
| Lychee Accord | Fruity | Floral (0–24h) | ✓ |
| Champagne Accord by Ahmad | Aldehydic | Fruity + Gourmand (0–5m) -> Fruity + Woody (Vetiver) (5m–2h) -> Woody (Vetiver / Orris Root, Cedarwood) (2h–24h) | ✗ |
| Gin Ginger Accord | Spicy | Citrus + Floral (0–1.5h) -> Floral (Jasmine / White Floral) (1.5h–24h) | ✗ |
| Spring Oolong Tea Accord (Qingxiang Type) | Green | Floral (0–24h) | ✓ |
| Ceylon Black Tea Accord | Green | Floral + Woody (0–6h) -> Woody (6h–18h) -> Woody + Musky (Clean White Musk) (18h–24h) | ✓ |
| Tobacco Key Accord | Balsamic, Gourmand, Leather, Tonka | Floral + Woody (0–3h) -> Woody (3h–12h) -> Woody + Musky (Clean White Musk) (12h–24h) | ✓ |

## 4. Sample Trace-Ingredient Hijacks (`<1%` wt -> `>=70%` occ @ `>=2h`, Top 15)
| Formula | Hijack Details | Skin Phases |
| :--- | :--- | :--- |
| Accord N° 207593 (Firmenich) | `Aldehyde C-12 Lauric Dodecanal (0.75% wt -> 100% occ @ 6.0h)` | Citrus (Orange / Mandarin) (0–4h) -> Citrus + Aldehydic (Waxy) (4h–6h) -> Aldehydic (Waxy / Fatty Aldehyde) (6h–12h) -> Faded (Sub-threshold) (12h–12h) |
| Lemon accord | `Geraniol (0.81% wt -> 100% occ @ 4.0h)` | Citrus + Green Herbal (0–5m) -> Citrus (Lemon) (5m–6h) -> Faded (Sub-threshold) (6h–6h) |
| Pomelo | `Iso E Super (0.97% wt -> 100% occ @ 18.0h)` | Citrus (Orange / Mandarin) (0–1.5h) -> Musky (Clean White Musk) + Woody (1.5h–18h) -> Woody (Cedarwood / Dry Wood) (18h–24h) |
| Accord N° 208092 Fruity (Firmenich) | `Aldehyde C-14 (gamma-undecalactone) (0.94% wt -> 71% occ @ 16.0h)` | Fruity (Apple / Pear) (0–1h) -> Rose (Fruity Tea Rose) (1h–12h) -> Gourmand (Coconut / Milky Lactonic) (12h–24h) -> Faded (Sub-threshold) (24h–24h) |
| Pomelo Accord | `Iso E Super (0.98% wt -> 100% occ @ 18.0h)` | Citrus (Orange / Mandarin) (0–1.5h) -> Musky (Clean White Musk) + Woody (1.5h–18h) -> Woody (Cedarwood / Dry Wood) (18h–24h) |
