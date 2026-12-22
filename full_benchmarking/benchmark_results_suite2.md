# AuraSense Benchmark Report: Suite 2 (Evaporation Accuracy — Scaffold-Split & Strict ML)

- **Runtime:** 405.57s (CPU, `Stage1MasterSimulator(use_empirical_refs=False)`, `22°C` blotter)
- **Protocol Fixes Applied:** Zero in-sample CSV leakage (5-fold Bemis-Murcko scaffold CV + external unseen Mayhew 2022 organics), `_EMPIRICAL_PHYS_REFS` disabled, fine early grid (`0.005h`), like-for-like TGSC sensory persistence $t_{\text{OAV}<1}$ tiering (`<12h / 12–96h / >96h`).
- **Dataset saved:** `full_benchmarking/bench2.json`

## Part A1: 5-Fold Bemis-Murcko Scaffold-Grouped CV (`master_physical_escape_dataset.csv`)

- **Evaluated Molecules:** 3396 | **Unique Scaffold Groups:** 605

| Metric | Scaffold-CV Value |
| :--- | ---: |
| **Vapor Pressure $\log_{10}(P_{\text{vap}}/\text{mmHg})$ MAE** | 0.644 |
| **Vapor Pressure $R^2$** | 0.8414 |
| **Vapor Pressure Spearman $\rho$** | 0.9364 |
| **Boiling Point (°C) MAE** | 21.15 °C |
| **Boiling Point $R^2$** | 0.8563 |

## Part A2: External Unseen Organic Test Set (Mayhew 2022, N_VP = 7, N_BP = 7)

| Metric | External Test Value |
| :--- | ---: |
| **Vapor Pressure $\log_{10}(P_{\text{vap}}/\text{mmHg})$ MAE (N=7)** | 0.422 |
| **Vapor Pressure Spearman $\rho$** | 0.8929 |
| **Boiling Point (°C) MAE (N=7)** | 19.05 °C |
| **Boiling Point Spearman $\rho$** | 0.7500 |

## Part B: Time-Resolved Evaporation & Sensory Persistence (25 Odorants + 15 Non-Odorants)

| Subset | N | Metric | Result |
| :--- | ---: | :--- | ---: |
| **Odorants (Mass Half-Life)** | 25 | Spearman $\rho$ ($t_{50}$ vs. TGSC hours) | **0.9656** |
| **Odorants (Mass Log-Scale)** | 25 | Pearson $r$ ($\log_{10} t_{50}$ vs. $\log_{10}$ TGSC) | **0.9605** |
| **Odorants (Sensory Persistence)** | 25 | Spearman $\rho$ ($t_{\text{OAV}<1}$ QSAR vs. TGSC hours) | **0.9778** |
| **Odorants (Sensory Log-Scale)** | 25 | Pearson $r$ ($\log_{10} t_{\text{OAV}<1}$ vs. $\log_{10}$ TGSC) | **0.9477** |
| **Odorants (Like-for-Like Tier)** | 25 | Tier Accuracy on $t_{\text{OAV}<1}$ (`<12h / 12–96h / >96h`) | **80.0%** (20/25) |
| **Non-Odorants (Evaporation)** | 15 | 24h Remaining Mass in Expected Range | **100.0%** (15/15) |
| **Non-Odorants (Strict QSAR Gate)** | 15 | Sub-Threshold (`max OAV < 1.0`, rules OFF) | **73.3%** (11/15) |
| **Non-Odorants (Hybrid Rule Gate)** | 15 | Sub-Threshold (`max OAV < 1.0`, rules ON) | **100.0%** (15/15) |

### Odorant Evaporation & Sensory Persistence Details (25 Molecules)

| Molecule | TGSC Tier | TGSC (h) | Sim $t_{50}$ (h) | Sim $t_{\text{OAV}<1}$ (h) | Rem 1h | Rem 24h | Pred Tier |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Ethyl Acetate | Top | 1.5 | 0.006 | 0.03 | 0.0% | 0.0% | Top ✓ |
| Ethyl Butyrate | Top | 2.0 | 0.040 | 0.11 | 0.0% | 0.0% | Top ✓ |
| Hexanal | Top | 3.0 | 0.080 | 0.24 | 0.0% | 0.0% | Top ✓ |
| Isoamyl Acetate | Top | 4.0 | 0.196 | 0.56 | 0.0% | 0.0% | Top ✓ |
| Alpha-Pinene | Top | 4.0 | 0.193 | 0.53 | 0.0% | 0.0% | Top ✓ |
| (R)-Limonene | Top | 8.0 | 0.704 | 1.65 | 29.8% | 0.0% | Top ✓ |
| Octanal | Top | 8.0 | 0.508 | 1.43 | 6.3% | 0.0% | Top ✓ |
| Eucalyptol | Top | 8.0 | 0.427 | 1.24 | 0.2% | 0.0% | Top ✓ |
| Linalyl Acetate | Top | 12.0 | 7.735 | 21.41 | 93.2% | 0.0% | Heart ✗ |
| L-Menthol | Heart | 14.0 | 13.289 | 36.10 | 96.1% | 12.4% | Heart ✓ |
| Linalool | Heart | 18.0 | 8.442 | 20.18 | 93.8% | 0.0% | Heart ✓ |
| 2-Phenylethanol | Heart | 24.0 | 37.774 | 95.64 | 98.6% | 67.8% | Heart ✓ |
| Citral | Heart | 24.0 | 25.996 | 72.33 | 97.9% | 53.3% | Heart ✓ |
| Geraniol | Heart | 48.0 | 36.819 | 102.06 | 98.5% | 66.3% | Base ✗ |
| Beta-Caryophyllene | Heart | 48.0 | 18.872 | 53.78 | 97.1% | 37.2% | Heart ✓ |
| Cinnamaldehyde | Heart | 48.0 | 40.773 | 113.74 | 98.7% | 69.8% | Base ✗ |
| Eugenol | Heart | 72.0 | 46.386 | 156.32 | 98.8% | 73.0% | Base ✗ |
| Alpha-Ionone | Heart | 80.0 | 32.835 | 103.75 | 98.2% | 61.7% | Base ✗ |
| Hedione | Base | 180.0 | 600.000 | 600.00 | 99.9% | 97.9% | Base ✓ |
| Ethyl Maltol | Base | 200.0 | 450.217 | 600.00 | 99.9% | 96.6% | Base ✓ |
| Cedrol | Base | 300.0 | 600.000 | 600.00 | 99.9% | 98.8% | Base ✓ |
| Coumarin | Base | 380.0 | 600.000 | 600.00 | 99.9% | 98.6% | Base ✓ |
| Vanillin | Base | 400.0 | 252.713 | 600.00 | 99.7% | 93.4% | Base ✓ |
| Ambroxan | Base | 450.0 | 600.000 | 600.00 | 99.9% | 98.7% | Base ✓ |
| Ethylene Brassylate | Base | 500.0 | 600.000 | 600.00 | 100.0% | 98.9% | Base ✓ |

### Non-Odorant Evaporation & Threshold Details (15 Molecules)

| Molecule | Class | Rem 1h | Rem 24h | Exp 24h Range | Evap OK | Max OAV (QSAR) | Max OAV (Rules) |
| :--- | :--- | ---: | ---: | :--- | :---: | ---: | ---: |
| Water | `volatile_non_odorant` | 0.0% | 0.0% | [0%, 5%] | ✓ | 1.71e-02 (✓) | 7.19e-04 (✓) |
| Perfluorohexane | `volatile_non_odorant` | 0.0% | 0.0% | [0%, 5%] | ✓ | 2.84e+00 (✗) | 6.18e-02 (✓) |
| Ethylene Glycol | `semi_volatile_carrier` | 97.0% | 30.8% | [0%, 35%] | ✓ | 7.10e+02 (✗) | 1.61e-04 (✓) |
| Propylene Glycol | `semi_volatile_carrier` | 92.6% | 0.0% | [0%, 35%] | ✓ | 1.70e-03 (✓) | 2.68e-04 (✓) |
| Dipropylene Glycol | `slow_carrier` | 99.1% | 79.6% | [15%, 85%] | ✓ | 4.43e-04 (✓) | 9.78e-05 (✓) |
| Glycerol | `non_volatile_carrier` | 100.0% | 99.3% | [85%, 100%] | ✓ | 2.04e-06 (✓) | 9.94e-07 (✓) |
| Triethyl Citrate | `non_volatile_carrier` | 99.9% | 98.4% | [85%, 100%] | ✓ | 1.10e-05 (✓) | 6.95e-05 (✓) |
| Diethyl Phthalate | `non_volatile_carrier` | 99.8% | 96.2% | [80%, 100%] | ✓ | 3.71e+02 (✗) | 1.55e-04 (✓) |
| Isopropyl Myristate | `non_volatile_carrier` | 100.0% | 99.0% | [85%, 100%] | ✓ | 4.15e+01 (✗) | 1.18e-05 (✓) |
| Tetraethylene Glycol | `non_volatile_carrier` | 100.0% | 99.4% | [90%, 100%] | ✓ | 2.52e-06 (✓) | 3.58e-07 (✓) |
| Squalane | `non_volatile_lipid` | 100.0% | 99.4% | [95%, 100%] | ✓ | 2.37e-07 (✓) | 2.98e-07 (✓) |
| Palmitic Acid | `non_volatile_lipid` | 100.0% | 99.3% | [95%, 100%] | ✓ | 3.18e-02 (✓) | 3.18e-02 (✓) |
| Stearic Acid | `non_volatile_lipid` | 100.0% | 99.3% | [95%, 100%] | ✓ | 5.21e-09 (✓) | 5.21e-09 (✓) |
| Urea | `non_volatile_solid` | 100.0% | 99.3% | [90%, 100%] | ✓ | 8.52e-07 (✓) | 8.52e-07 (✓) |
| Sucrose | `non_volatile_solid` | 100.0% | 99.3% | [95%, 100%] | ✓ | 2.68e-07 (✓) | 2.67e-07 (✓) |
