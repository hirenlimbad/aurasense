# AuraSense Benchmark Report: Suite 2 (Evaporation Accuracy — Scaffold-Split & Strict ML)

- **Runtime:** 461.25s (CPU, `Stage1MasterSimulator(use_empirical_refs=False)`, `22°C` blotter)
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
| **Vapor Pressure $\log_{10}(P_{\text{vap}}/\text{mmHg})$ MAE (N=7)** | 0.555 |
| **Vapor Pressure Spearman $\rho$** | 0.8929 |
| **Boiling Point (°C) MAE (N=7)** | 17.63 °C |
| **Boiling Point Spearman $\rho$** | 0.7500 |

## Part B: Time-Resolved Evaporation & Sensory Persistence (25 Odorants + 15 Non-Odorants)

| Subset | N | Metric | Result |
| :--- | ---: | :--- | ---: |
| **Odorants (Mass Half-Life)** | 25 | Spearman $\rho$ ($t_{50}$ vs. TGSC hours) | **0.9609** |
| **Odorants (Mass Log-Scale)** | 25 | Pearson $r$ ($\log_{10} t_{50}$ vs. $\log_{10}$ TGSC) | **0.9430** |
| **Odorants (Sensory Persistence)** | 25 | Spearman $\rho$ ($t_{\text{OAV}<1}$ QSAR vs. TGSC hours) | **0.8248** |
| **Odorants (Sensory Log-Scale)** | 25 | Pearson $r$ ($\log_{10} t_{\text{OAV}<1}$ vs. $\log_{10}$ TGSC) | **0.7812** |
| **Odorants (Like-for-Like Tier)** | 25 | Tier Accuracy on $t_{\text{OAV}<1}$ (`<12h / 12–96h / >96h`) | **68.0%** (17/25) |
| **Non-Odorants (Evaporation)** | 15 | 24h Remaining Mass in Expected Range | **93.3%** (14/15) |
| **Non-Odorants (Strict QSAR Gate)** | 15 | Sub-Threshold (`max OAV < 1.0`, rules OFF) | **60.0%** (9/15) |
| **Non-Odorants (Hybrid Rule Gate)** | 15 | Sub-Threshold (`max OAV < 1.0`, rules ON) | **100.0%** (15/15) |

### Odorant Evaporation & Sensory Persistence Details (25 Molecules)

| Molecule | TGSC Tier | TGSC (h) | Sim $t_{50}$ (h) | Sim $t_{\text{OAV}<1}$ (h) | Rem 1h | Rem 24h | Pred Tier |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Ethyl Acetate | Top | 1.5 | 0.003 | 0.01 | 0.0% | 0.0% | Top ✓ |
| Ethyl Butyrate | Top | 2.0 | 0.016 | 0.14 | 0.0% | 0.0% | Top ✓ |
| Hexanal | Top | 3.0 | 0.038 | 0.18 | 0.0% | 0.0% | Top ✓ |
| Isoamyl Acetate | Top | 4.0 | 0.113 | 0.46 | 0.0% | 0.0% | Top ✓ |
| Alpha-Pinene | Top | 4.0 | 0.125 | 0.45 | 0.0% | 0.0% | Top ✓ |
| (R)-Limonene | Top | 8.0 | 0.504 | 1.51 | 10.8% | 0.0% | Top ✓ |
| Octanal | Top | 8.0 | 0.562 | 2.03 | 17.9% | 0.0% | Top ✓ |
| Eucalyptol | Top | 8.0 | 0.270 | 0.98 | 0.0% | 0.0% | Top ✓ |
| Linalyl Acetate | Top | 12.0 | 11.097 | 36.81 | 94.5% | 4.9% | Heart ✗ |
| L-Menthol | Heart | 14.0 | 37.764 | 113.94 | 98.3% | 67.1% | Base ✗ |
| Linalool | Heart | 18.0 | 7.579 | 19.97 | 92.3% | 0.0% | Heart ✓ |
| 2-Phenylethanol | Heart | 24.0 | 58.295 | 156.98 | 98.9% | 78.0% | Base ✗ |
| Citral | Heart | 24.0 | 27.441 | 80.64 | 97.7% | 55.2% | Heart ✓ |
| Geraniol | Heart | 48.0 | 51.122 | 150.59 | 98.7% | 74.5% | Base ✗ |
| Beta-Caryophyllene | Heart | 48.0 | 22.628 | 67.90 | 97.2% | 47.2% | Heart ✓ |
| Cinnamaldehyde | Heart | 48.0 | 47.046 | 142.47 | 98.7% | 73.1% | Base ✗ |
| Eugenol | Heart | 72.0 | 90.306 | 286.02 | 99.2% | 84.5% | Base ✗ |
| Alpha-Ionone | Heart | 80.0 | 56.499 | 169.99 | 98.7% | 75.9% | Base ✗ |
| Hedione | Base | 180.0 | 600.000 | 600.00 | 99.9% | 98.4% | Base ✓ |
| Ethyl Maltol | Base | 200.0 | 554.063 | 600.00 | 99.9% | 97.0% | Base ✓ |
| Cedrol | Base | 300.0 | 600.000 | 600.00 | 99.9% | 97.5% | Base ✓ |
| Coumarin | Base | 380.0 | 600.000 | 600.00 | 99.9% | 98.8% | Base ✓ |
| Vanillin | Base | 400.0 | 257.775 | 600.00 | 99.7% | 93.5% | Base ✓ |
| Ambroxan | Base | 450.0 | 600.000 | 0.46 | 99.9% | 98.7% | Top ✗ |
| Ethylene Brassylate | Base | 500.0 | 600.000 | 600.00 | 100.0% | 98.9% | Base ✓ |

### Non-Odorant Evaporation & Threshold Details (15 Molecules)

| Molecule | Class | Rem 1h | Rem 24h | Exp 24h Range | Evap OK | Max OAV (QSAR) | Max OAV (Rules) |
| :--- | :--- | ---: | ---: | :--- | :---: | ---: | ---: |
| Water | `volatile_non_odorant` | 0.0% | 0.0% | [0%, 5%] | ✓ | 9.75e-02 (✓) | 1.82e-03 (✓) |
| Perfluorohexane | `volatile_non_odorant` | 0.0% | 0.0% | [0%, 5%] | ✓ | 5.18e+00 (✗) | 6.60e-02 (✓) |
| Ethylene Glycol | `semi_volatile_carrier` | 98.4% | 67.6% | [0%, 35%] | ✗ | 7.12e+02 (✗) | 1.30e-04 (✓) |
| Propylene Glycol | `semi_volatile_carrier` | 94.6% | 0.6% | [0%, 35%] | ✓ | 1.93e+03 (✗) | 2.57e-04 (✓) |
| Dipropylene Glycol | `slow_carrier` | 99.1% | 81.7% | [15%, 85%] | ✓ | 5.76e-04 (✓) | 1.13e-04 (✓) |
| Glycerol | `non_volatile_carrier` | 100.0% | 99.4% | [85%, 100%] | ✓ | 1.89e-06 (✓) | 7.94e-07 (✓) |
| Triethyl Citrate | `non_volatile_carrier` | 99.9% | 98.7% | [85%, 100%] | ✓ | 1.92e-05 (✓) | 3.66e-05 (✓) |
| Diethyl Phthalate | `non_volatile_carrier` | 99.9% | 98.5% | [80%, 100%] | ✓ | 2.91e+02 (✗) | 1.27e-04 (✓) |
| Isopropyl Myristate | `non_volatile_carrier` | 100.0% | 99.1% | [85%, 100%] | ✓ | 4.42e+01 (✗) | 1.24e-05 (✓) |
| Tetraethylene Glycol | `non_volatile_carrier` | 100.0% | 99.4% | [90%, 100%] | ✓ | 3.28e+00 (✗) | 1.24e-07 (✓) |
| Squalane | `non_volatile_lipid` | 100.0% | 99.4% | [95%, 100%] | ✓ | 9.22e-02 (✓) | 2.83e-07 (✓) |
| Palmitic Acid | `non_volatile_lipid` | 100.0% | 99.3% | [95%, 100%] | ✓ | 4.96e-02 (✓) | 4.96e-02 (✓) |
| Stearic Acid | `non_volatile_lipid` | 100.0% | 99.3% | [95%, 100%] | ✓ | 8.06e-02 (✓) | 8.06e-02 (✓) |
| Urea | `non_volatile_solid` | 100.0% | 99.3% | [90%, 100%] | ✓ | 1.24e-06 (✓) | 1.24e-06 (✓) |
| Sucrose | `non_volatile_solid` | 100.0% | 99.3% | [95%, 100%] | ✓ | 1.18e-06 (✓) | 4.81e-07 (✓) |
