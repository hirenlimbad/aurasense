# AuraSense

Physics-coupled, sequentially trained machine learning pipeline for **time-evolving fragrance simulation**. Given any multi-ingredient formulation (`SMILES` + ratios), substrate (`blotter`, `skin`, or `glass`), and constant or time-varying temperature schedule `T(t)`, AuraSense predicts how the scent evolves across `0–24 h` with calibrated **90% confidence note sets**.

## Repository Structure

```text
aurasense/
├── v3_stage1/                # Stage 1: Oxidation (1A Quantum), Evaporation (1B Thermo) & Physics Bridge (UNIFAC + C-ODE)
├── v3_stage2/                # Stage 2: Human Smell Manifold (GINEConv + Tabular MLP + FiLM + GPCR Pooling on S^63)
├── v3_stage3/                # Stage 3: Thresholds (ODT QSAR), Mixture Psychophysics, Semantics v6 & Split Conformal
├── aurasense_studio/         # Native desktop app (Rust, Axum, SQLite, Tao/Wry)
├── web_app/                  # Standalone web frontend + Python API server
├── benchmarks/               # Public perception & mixture benchmarks (GoodScents, DREAM, Snitz, Ravia)
├── full_benchmarking/        # End-to-end lifecycle, crossover, conformal fairness, ODT & temperature suites
├── evaporation_papers/       # Literature validation scripts (ASTM D3539, Spaska, Teixeira, Kasting, Deacon)
├── olfactory_data_extracted/ # Real-world perfumer formula & pyramid audit scripts/reports
├── docs/
│   ├── architecture.md       # ML-only system architecture specification
│   ├── benchmarks.md         # Deduplicated canonical benchmark summary
│   └── public-benchmarks.md  # Public-facing benchmark descriptions & provenance
└── assets/studio/            # AuraSense Studio screenshots
    ├── scent-1-blotter.png
    ├── scent-2-skin.png
    └── scent-3-lpg.png
```

> **Model weights:** Pretrained checkpoints (`*.pt`, `*.joblib`, **~737 MB total**) are hosted on Hugging Face at **[hirenlimbad/aura_sense](https://huggingface.co/hirenlimbad/aura_sense)** and intentionally excluded from Git. You can launch AuraSense Studio right away in **Explore Mode** and click **Download Weights (~737 MB)** inside the app UI, or fetch them ahead of time with `python download_weights.py`.

## Quickstart: Install & Launch

```bash
git clone https://github.com/hirenlimbad/aurasense.git
cd aurasense
pip install -r requirements.txt

# Optional: pre-download weights from Hugging Face (~737 MB)
# (or skip this and click "Download Weights" directly inside the app UI)
python download_weights.py
```

*(Alternatively, using the Hugging Face CLI: `hf download hirenlimbad/aura_sense --local-dir . --exclude README.md`.)*

## Running AuraSense Studio & Web UI

Both launch immediately even before weights are downloaded — browse the dashboard, materials library, and saved formulations freely, then click **Download Weights** when you're ready to run live predictions:

- **AuraSense Studio (Desktop):** `cd aurasense_studio && cargo build --release && ./launch_studio.sh`
- **Web App:** `bash web_app/run_server.sh`

## Training from Scratch & Benchmarks

```bash
# 1. Stage 1B thermodynamic ensembles (5-fold Bemis-Murcko scaffold CV)
#    (Stage 1A checkpoints live under v3_stage1/dft_super_ensemble/)
python v3_stage1/models/train_escape_predictor.py

# 2. Curate & train Stage 2 neural sensory manifold (frozen Stage 1)
python v3_stage2/data/curate_stage2_data.py
python v3_stage2/train_stage2.py

# 3. Fit Stage 3 ZCA whitening, ODT QSAR, mixture psychophysics & semantics v6
python v3_stage3/data/fit_zca_whitening.py
python v3_stage3/models/train_odt_predictor.py
python v3_stage3/data/fit_mixture_psychophysics.py
python v3_stage3/data/build_v4_semantic_classifier.py

# 4. Run benchmarks (strict pure-ML mode: zero empirical lookup tables)
python evaporation_papers/itr1/eval_evaporation_papers.py
python evaporation_papers/itr2/eval_itr2_papers.py
python full_benchmarking/eval_bench1_and_bench3.py
python full_benchmarking/eval_suite2_evaporation.py
python full_benchmarking/eval_suite3_crossover.py
python full_benchmarking/eval_suite4_conformal_fairness.py
python full_benchmarking/eval_suite5_non_odorant.py
python full_benchmarking/eval_suite7_temp_interpolation.py
python benchmarks/run_public_benchmarks.py
python olfactory_data_extracted/eval_olfactorian_benchmark.py
python olfactory_data_extracted/audit_odt_and_volatility.py
```

## Screenshots

| Scent 1 (Blotter, 25 °C) | Scent 2 (14 Materials, Skin 32 °C) | Scent 3 (LPG Odorant Test, Skin 32 °C) |
| :---: | :---: | :---: |
| ![Scent 1](assets/studio/scent-1-blotter.png) | ![Scent 2](assets/studio/scent-2-skin.png) | ![Scent 3](assets/studio/scent-3-lpg.png) |

## Scope & Caveats

- All reported benchmarks are retrospective against peer-reviewed literature, public datasets, scraped community formulas, and synthetic suites. **No in-house wet-lab GC–MS or human sniffing trials have been conducted yet.**
- Inputs are single-chemical `SMILES`; natural essential oils and absolutes require chemical decomposition.
- 2D fingerprints in Stages 2–3 do not yet separate chiral enantiomers such as `(R)-` vs. `(S)-carvone`.
