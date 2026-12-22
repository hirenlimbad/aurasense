# AuraSense Benchmark Report: Suite 5 (Non-Odorant vs. Odorant Identification — Unseen External)

- **Runtime:** 160.22s (CPU, `Stage1MasterSimulator(use_empirical_refs=False)`, `max_oav` over `t in [0, 0.25, 1, 4, 24]h`)
- **Protocol Fixes Applied:** Zero `EMPIRICAL_ODT_TABLE` lookup bypass, zero `t=0.0h` `min_bloom` masking, evaluated on **external unseen organic molecules** from Mayhew et al. (PNAS 2022) disjoint from `master_physical_escape_dataset.csv` and `stage2_semantic_dataset.pt`.

## 1. Primary Benchmark: Unseen Mayhew 2022 Organics (N = 234: 128 Odor / 106 Odorless)

| Metric | Strict ML QSAR (No Rules, No Table) | Hybrid (Non-Odorant Rules + QSAR, No Table) |
| :--- | ---: | ---: |
| **ROC-AUC ($\log_{10} \text{max OAV}$)** | **0.9576** | **0.9592** |
| **PR-AUC** | 0.9726 | 0.9742 |
| **Overall Accuracy (`OAV >= 1.0`)** | **89.7%** (210/234) | **89.7%** (210/234) |
| **Balanced Accuracy** | **90.5%** | **90.5%** |
| **Non-Odorant Specificity (TNR)** | 99.1% (105/106) | 99.1% (105/106) |
| **Odorant Recall (TPR)** | 82.0% (105/128) | 82.0% (105/128) |
| **Precision / F1** | 99.1% / 89.7% | 99.1% / 89.7% |

## 2. Secondary Diagnostic: Curated 40-Molecule Set (No `EMPIRICAL_ODT_TABLE`, Full-Trajectory `max_oav`)

| Mode | Overall Acc | Balanced Acc | Non-Odorant TNR | Odorant TPR | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Strict ML QSAR (No Rules, No Table)** | 85.0% (34/40) | 85.0% | 70.0% (14/20) | 100.0% (20/20) | 0.9400 |
| **Hybrid (Rules + QSAR, No Table)** | 100.0% (40/40) | 100.0% | 100.0% (20/20) | 100.0% (20/20) | 1.0000 |

### Curated 40-Molecule Strict ML QSAR Details

| Molecule | True Label | Sub-Type | Max OAV (QSAR) | Pred (QSAR) | Max OAV (Rules) | Pred (Rules) |
| :--- | :--- | :--- | ---: | :---: | ---: | :---: |
| Water | Non-Odorant | `volatile_odorless` | 1.22e-02 | ✓ | 7.19e-04 | ✓ |
| Perfluorohexane | Non-Odorant | `volatile_odorless` | 8.31e-01 | ✓ | 6.18e-02 | ✓ |
| Perfluorodecalin | Non-Odorant | `volatile_odorless` | 2.98e-03 | ✓ | 4.44e-05 | ✓ |
| Hexadecane | Non-Odorant | `non_volatile_paraffin` | 5.58e+00 | ✗ | 1.96e-05 | ✓ |
| Octadecane | Non-Odorant | `non_volatile_paraffin` | 1.58e+00 | ✗ | 5.56e-06 | ✓ |
| Ethylene Glycol | Non-Odorant | `carrier_solvent` | 4.05e+02 | ✗ | 1.58e-04 | ✓ |
| Propylene Glycol | Non-Odorant | `carrier_solvent` | 5.47e-04 | ✓ | 2.65e-04 | ✓ |
| Dipropylene Glycol | Non-Odorant | `carrier_solvent` | 3.61e-04 | ✓ | 9.64e-05 | ✓ |
| Glycerol | Non-Odorant | `carrier_solvent` | 4.37e-07 | ✓ | 6.57e-07 | ✓ |
| Triethyl Citrate | Non-Odorant | `carrier_solvent` | 1.13e-05 | ✓ | 5.94e-05 | ✓ |
| Diethyl Phthalate | Non-Odorant | `carrier_solvent` | 2.39e+02 | ✗ | 1.30e-04 | ✓ |
| Isopropyl Myristate | Non-Odorant | `carrier_solvent` | 3.63e+01 | ✗ | 9.30e-06 | ✓ |
| Tetraethylene Glycol | Non-Odorant | `carrier_solvent` | 3.65e+00 | ✗ | 2.86e-07 | ✓ |
| Squalane | Non-Odorant | `lipid_fatty_acid` | 1.82e-07 | ✓ | 2.23e-07 | ✓ |
| Palmitic Acid | Non-Odorant | `lipid_fatty_acid` | 8.81e-10 | ✓ | 8.81e-10 | ✓ |
| Stearic Acid | Non-Odorant | `lipid_fatty_acid` | 9.74e-10 | ✓ | 9.74e-10 | ✓ |
| Oleic Acid | Non-Odorant | `lipid_fatty_acid` | 4.35e-09 | ✓ | 4.35e-09 | ✓ |
| Urea | Non-Odorant | `polar_solid` | 4.99e-08 | ✓ | 4.99e-08 | ✓ |
| Sucrose | Non-Odorant | `polar_solid` | 8.54e-08 | ✓ | 1.21e-07 | ✓ |
| Glycine | Non-Odorant | `polar_solid` | 6.84e-11 | ✓ | 1.15e-10 | ✓ |
| Limonene | Odorant | `top_odorant` | 1.01e+03 | ✓ | 1.01e+03 | ✓ |
| Ethyl Butyrate | Odorant | `top_odorant` | 4.48e+05 | ✓ | 4.48e+05 | ✓ |
| cis-3-Hexenol | Odorant | `top_odorant` | 5.25e+03 | ✓ | 5.25e+03 | ✓ |
| Isoamyl Acetate | Odorant | `top_odorant` | 2.24e+04 | ✓ | 2.24e+04 | ✓ |
| Octanal | Odorant | `top_odorant` | 2.26e+05 | ✓ | 2.26e+05 | ✓ |
| Citral | Odorant | `top_odorant` | 1.02e+03 | ✓ | 1.02e+03 | ✓ |
| Linalool | Odorant | `heart_odorant` | 4.77e+02 | ✓ | 4.77e+02 | ✓ |
| Geraniol | Odorant | `heart_odorant` | 5.41e+02 | ✓ | 5.41e+02 | ✓ |
| Eugenol | Odorant | `heart_odorant` | 9.70e+03 | ✓ | 9.70e+03 | ✓ |
| 2-Acetylpyrazine | Odorant | `potent_trace_odorant` | 1.37e+02 | ✓ | 1.37e+02 | ✓ |
| Geosmin | Odorant | `potent_trace_odorant` | 1.44e+02 | ✓ | 1.44e+02 | ✓ |
| 1-Octen-3-one | Odorant | `potent_trace_odorant` | 5.45e+04 | ✓ | 5.45e+04 | ✓ |
| Vanillin | Odorant | `base_odorant` | 7.54e+01 | ✓ | 7.54e+01 | ✓ |
| Coumarin | Odorant | `base_odorant` | 2.33e+01 | ✓ | 2.33e+01 | ✓ |
| Hedione | Odorant | `base_odorant` | 5.42e+01 | ✓ | 5.42e+01 | ✓ |
| Ambroxan | Odorant | `heavy_base_musk` | 6.00e+00 | ✓ | 6.00e+00 | ✓ |
| Galaxolide | Odorant | `heavy_base_musk` | 2.20e+01 | ✓ | 2.20e+01 | ✓ |
| Ethylene Brassylate | Odorant | `heavy_base_musk` | 5.78e+01 | ✓ | 5.78e+01 | ✓ |
| Cedrol | Odorant | `heavy_base_musk` | 1.78e+01 | ✓ | 1.78e+01 | ✓ |
| Muscone | Odorant | `heavy_base_musk` | 1.36e+02 | ✓ | 1.36e+02 | ✓ |
