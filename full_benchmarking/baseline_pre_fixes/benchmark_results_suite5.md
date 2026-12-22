# AuraSense Benchmark Report: Suite 5 (Non-Odorant vs. Odorant Identification — Unseen External)

- **Runtime:** 256.46s (CPU, `Stage1MasterSimulator(use_empirical_refs=False)`, `max_oav` over `t in [0, 0.25, 1, 4, 24]h`)
- **Protocol Fixes Applied:** Zero `EMPIRICAL_ODT_TABLE` lookup bypass, zero `t=0.0h` `min_bloom` masking, evaluated on **external unseen organic molecules** from Mayhew et al. (PNAS 2022) disjoint from `master_physical_escape_dataset.csv` and `stage2_semantic_dataset.pt`.

## 1. Primary Benchmark: Unseen Mayhew 2022 Organics (N = 234: 128 Odor / 106 Odorless)

| Metric | Strict ML QSAR (No Rules, No Table) | Hybrid (Non-Odorant Rules + QSAR, No Table) |
| :--- | ---: | ---: |
| **ROC-AUC ($\log_{10} \text{max OAV}$)** | **0.9500** | **0.9556** |
| **PR-AUC** | 0.9515 | 0.9563 |
| **Overall Accuracy (`OAV >= 1.0`)** | **86.3%** (202/234) | **86.3%** (202/234) |
| **Balanced Accuracy** | **87.3%** | **87.3%** |
| **Non-Odorant Specificity (TNR)** | 97.2% (103/106) | 97.2% (103/106) |
| **Odorant Recall (TPR)** | 77.3% (99/128) | 77.3% (99/128) |
| **Precision / F1** | 97.1% / 86.1% | 97.1% / 86.1% |

## 2. Secondary Diagnostic: Curated 40-Molecule Set (No `EMPIRICAL_ODT_TABLE`, Full-Trajectory `max_oav`)

| Mode | Overall Acc | Balanced Acc | Non-Odorant TNR | Odorant TPR | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Strict ML QSAR (No Rules, No Table)** | 82.5% (33/40) | 82.5% | 65.0% (13/20) | 100.0% (20/20) | 0.8950 |
| **Hybrid (Rules + QSAR, No Table)** | 100.0% (40/40) | 100.0% | 100.0% (20/20) | 100.0% (20/20) | 1.0000 |

### Curated 40-Molecule Strict ML QSAR Details

| Molecule | True Label | Sub-Type | Max OAV (QSAR) | Pred (QSAR) | Max OAV (Rules) | Pred (Rules) |
| :--- | :--- | :--- | ---: | :---: | ---: | :---: |
| Water | Non-Odorant | `volatile_odorless` | 5.52e-02 | ✓ | 1.45e-03 | ✓ |
| Perfluorohexane | Non-Odorant | `volatile_odorless` | 1.79e+00 | ✗ | 6.60e-02 | ✓ |
| Perfluorodecalin | Non-Odorant | `volatile_odorless` | 8.09e+03 | ✗ | 1.54e-04 | ✓ |
| Hexadecane | Non-Odorant | `non_volatile_paraffin` | 1.79e+00 | ✗ | 6.39e-06 | ✓ |
| Octadecane | Non-Odorant | `non_volatile_paraffin` | 2.88e-01 | ✓ | 1.07e-06 | ✓ |
| Ethylene Glycol | Non-Odorant | `carrier_solvent` | 1.77e+02 | ✗ | 1.07e-04 | ✓ |
| Propylene Glycol | Non-Odorant | `carrier_solvent` | 1.71e-03 | ✓ | 2.12e-04 | ✓ |
| Dipropylene Glycol | Non-Odorant | `carrier_solvent` | 4.44e+02 | ✗ | 9.39e-05 | ✓ |
| Glycerol | Non-Odorant | `carrier_solvent` | 2.49e-07 | ✓ | 1.59e-07 | ✓ |
| Triethyl Citrate | Non-Odorant | `carrier_solvent` | 2.29e-06 | ✓ | 6.10e-06 | ✓ |
| Diethyl Phthalate | Non-Odorant | `carrier_solvent` | 4.67e+01 | ✗ | 2.05e-05 | ✓ |
| Isopropyl Myristate | Non-Odorant | `carrier_solvent` | 5.39e+00 | ✗ | 1.51e-06 | ✓ |
| Tetraethylene Glycol | Non-Odorant | `carrier_solvent` | 1.42e-01 | ✓ | 1.44e-08 | ✓ |
| Squalane | Non-Odorant | `lipid_fatty_acid` | 8.72e-03 | ✓ | 2.93e-08 | ✓ |
| Palmitic Acid | Non-Odorant | `lipid_fatty_acid` | 1.49e-02 | ✓ | 1.49e-02 | ✓ |
| Stearic Acid | Non-Odorant | `lipid_fatty_acid` | 6.29e-10 | ✓ | 6.29e-10 | ✓ |
| Oleic Acid | Non-Odorant | `lipid_fatty_acid` | 3.56e-02 | ✓ | 3.56e-02 | ✓ |
| Urea | Non-Odorant | `polar_solid` | 8.89e-08 | ✓ | 8.89e-08 | ✓ |
| Sucrose | Non-Odorant | `polar_solid` | 3.46e-07 | ✓ | 2.58e-07 | ✓ |
| Glycine | Non-Odorant | `polar_solid` | 1.84e-08 | ✓ | 1.13e-08 | ✓ |
| Limonene | Odorant | `top_odorant` | 1.17e+03 | ✓ | 1.17e+03 | ✓ |
| Ethyl Butyrate | Odorant | `top_odorant` | 4.29e+05 | ✓ | 4.29e+05 | ✓ |
| cis-3-Hexenol | Odorant | `top_odorant` | 4.41e+03 | ✓ | 4.41e+03 | ✓ |
| Isoamyl Acetate | Odorant | `top_odorant` | 2.28e+04 | ✓ | 2.28e+04 | ✓ |
| Octanal | Odorant | `top_odorant` | 2.05e+05 | ✓ | 2.05e+05 | ✓ |
| Citral | Odorant | `top_odorant` | 1.25e+03 | ✓ | 1.25e+03 | ✓ |
| Linalool | Odorant | `heart_odorant` | 6.01e+02 | ✓ | 6.01e+02 | ✓ |
| Geraniol | Odorant | `heart_odorant` | 4.63e+02 | ✓ | 4.63e+02 | ✓ |
| Eugenol | Odorant | `heart_odorant` | 5.78e+03 | ✓ | 5.78e+03 | ✓ |
| 2-Acetylpyrazine | Odorant | `potent_trace_odorant` | 2.89e+02 | ✓ | 2.89e+02 | ✓ |
| Geosmin | Odorant | `potent_trace_odorant` | 1.63e+02 | ✓ | 1.63e+02 | ✓ |
| 1-Octen-3-one | Odorant | `potent_trace_odorant` | 4.95e+04 | ✓ | 4.95e+04 | ✓ |
| Vanillin | Odorant | `base_odorant` | 9.80e+00 | ✓ | 9.80e+00 | ✓ |
| Coumarin | Odorant | `base_odorant` | 7.78e+00 | ✓ | 7.78e+00 | ✓ |
| Hedione | Odorant | `base_odorant` | 2.26e+01 | ✓ | 2.26e+01 | ✓ |
| Ambroxan | Odorant | `heavy_base_musk` | 4.88e+00 | ✓ | 4.88e+00 | ✓ |
| Galaxolide | Odorant | `heavy_base_musk` | 4.98e+01 | ✓ | 4.98e+01 | ✓ |
| Ethylene Brassylate | Odorant | `heavy_base_musk` | 1.51e+01 | ✓ | 1.51e+01 | ✓ |
| Cedrol | Odorant | `heavy_base_musk` | 8.76e+01 | ✓ | 8.76e+01 | ✓ |
| Muscone | Odorant | `heavy_base_musk` | 3.59e+01 | ✓ | 3.59e+01 | ✓ |
