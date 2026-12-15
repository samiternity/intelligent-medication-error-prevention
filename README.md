# Intelligent Medication Error Prevention (IMEP)

> End-to-end clinical decision-support ML pipeline for severity-aware Drug-Drug Interaction (DDI) prediction, active safer intra-class alternative recommendation, WHO ATC duplicate-therapy & ISMP Look-Alike Sound-Alike (LASA) guardrails, RDKit 2D substructure explainability, and Warm-vs-Cold ($S_0 / S_1 / S_2$) calibration auditing.

| Field | Details |
| :--- | :--- |
| **Course** | Machine Learning Lab (5th Semester, BS Artificial Intelligence) |
| **Authors** | Sami Ullah (`02-136242-013`) & Faizan Raza (`02-136242-014`) |
| **Instructor** | Sir Ahsan |
| **Stack** | Python 3.10+, `uv`, PyTorch 2.x, PyTorch Geometric >= 2.5, RDKit >= 2023.09, XGBoost >= 2.0, SHAP >= 0.45, Streamlit >= 1.32 |
| **Reproducibility** | Global seed `42` pinned across Python, NumPy, PyTorch, CUDA, and scikit-learn/XGBoost |

---

## 1. Overview & 4-Layer Medication Safety Architecture

Evaluating a $2$-to-$5$ drug **Regimen** (producing $\binom{n}{2}$ unordered **Drug Pairs**), IMEP goes beyond static interaction lookup tables by executing four integrated safety layers in under **2.0 seconds on CPU**:

1. **Layer 1 — Severity-Aware Pairwise DDI Risk Prediction:**
   - Strictly order-invariant feature construction and scoring: $f(A, B) = f(B, A)$ within $10^{-6}$ (see [ADR-0002](docs/adr/0002-symmetric-feature-and-gnn-interface.md)).
   - Separates calibrated interaction probability $P(\text{DDI} \mid A, B)$ from 3-class clinical **Severity Tier** (`Minor`, `Moderate`, `Major`), combining them into a composite **Risk Index**:
     $$\text{RiskIndex}(A, B) = P(\text{DDI} \mid A, B) \times \left(0.25\,P(\text{Minor}) + 0.60\,P(\text{Moderate}) + 1.00\,P(\text{Major})\right)$$
   - Multi-paradigm model suite: `DrugDegreeBaseline` (popularity lower bound), `LogisticRegression` (L2), `RandomForest`, `XGBoost` (symmetric 6,155-dim ECFP4 + RDKit descriptors), custom PyTorch Geometric `SiameseGIN` and `SiameseGATv2`, and a validation-tuned `HybridEnsemble` (XGBoost + Siamese GATv2).
2. **Layer 2 — Active Safer Alternative Recommender:**
   - When a **Major** DDI or duplicate therapeutic class is flagged, queries candidate **ATC Substitutes** $B'$ sharing the offending drug's WHO ATC Level-4 (or fallback Level-3 / analgesic) therapeutic class.
   - Re-scores the **entire regimen** $(C_i, B')$ for every substitute and ranks the top-3 lowest-risk swaps by full-regimen $\Delta\text{Risk}$.
3. **Layer 3 — Deterministic WHO ATC & Phonetic ISMP LASA Guardrails:**
   - **ATC Duplicate Therapy:** Flags co-prescribed distinct drugs sharing WHO ATC Level-4 (5-character chemical subgroup, e.g., `M01AE`) or Level-3 (4-character pharmacological subgroup) codes.
   - **ISMP LASA Name-Confusion Screening:** Detects Look-Alike Sound-Alike dispensing hazards using curated ISMP confused pairs plus Double Metaphone phonetic encoding and normalized Levenshtein similarity.
4. **Layer 4 — RDKit 2D Substructure Explainability & $S_0 / S_1 / S_2$ Calibration Audit:**
   - Projects positive **TreeSHAP** Morgan ECFP4 attributions via RDKit `bitInfo` atom environments (and **Siamese GATv2** atom-level attention weights) directly onto highlighted 2D molecular SVGs.
   - Audits **Calibration Drift** (ECE and Brier Score before/after validation-fitted Platt & Temperature scaling) across **Warm-Start ($S_0$)**, **Half-Cold ($S_1$)**, and **Full-Cold ($S_2$)** splits, surfacing explicit **In-Distribution vs. Cold-Start confidence badges** in the UI.

---

## 2. Repository Layout

```text
intelligent-medication-error-prevention/
├── README.md                                  # Project documentation, quickstart, and benchmark summary
├── prd.md                                     # Product Requirements Document
├── GLOSSARY.md                                # Canonical domain vocabulary
├── CODING_STANDARDS.md                        # Reproducibility, invariance, and leakage standards
├── pyproject.toml                             # uv-managed Python 3.10+ dependencies & tool config
├── docs/
│   └── adr/
│       ├── 0001-kaggle-gpu-training-boundary.md
│       ├── 0002-symmetric-feature-and-gnn-interface.md
│       └── 0003-pu-negative-sampling-and-cold-splits.md
├── data/
│   └── raw/                                   # Local raw caches (ISMP LASA list, reference lookups)
├── kaggle_pipeline/
│   ├── kernel-metadata.json                   # Kaggle GPU kernel configuration (enable_gpu: true)
│   └── run_pipeline.py                        # End-to-end Kaggle Tesla T4 GPU training & benchmark script
├── artifacts/                                 # Downloaded Kaggle GPU outputs (models, JSON/CSV/Parquet)
│   ├── eda_stats.json
│   ├── splits_summary.json
│   ├── drug_catalog.parquet
│   ├── benchmark_results.json
│   ├── benchmark_table.csv
│   ├── calibration_audit.json
│   ├── ablation_neg_sampling.json
│   ├── pytdc_secondary_benchmark.json
│   ├── error_analysis_s1_s2.json
│   └── models/
│       ├── degree_baseline.joblib
│       ├── xgb_ddi.joblib
│       ├── siamese_gin.pt
│       ├── siamese_gatv2.pt
│       ├── gnn_calibrators.json
│       └── hybrid_ensemble.json
├── notebooks/
│   ├── 01_eda_and_cold_splits.ipynb           # Severity balance, degree power-law, Murcko scaffolds, leakage audit
│   ├── 02_baselines_shap_and_calibration.ipynb# S0/S1/S2 table, PU ablation, reliability diagrams, PyTDC, TreeSHAP SVG
│   └── 03_error_analysis_s1_s2.ipynb          # 5 False Positives & 5 False Negatives deep-dive across S1 & S2
├── src/
│   ├── __init__.py                            # Global SEED=42, SEVERITY_LABELS, SEVERITY_WEIGHTS
│   ├── catalog.py                             # DDInter CSV ingestion, WHO ATC parsing, SMILES resolution
│   ├── dataset.py                             # Leakage-free S0/S1/S2 splitter & Uniform/Degree-Matched PU sampling
│   ├── features.py                            # RDKit sanitization, 6155-dim symmetric ECFP4 + bitInfo, PyG graphs
│   ├── models_classical.py                    # DrugDegreeBaseline, LogisticRegressionDDI, RandomForestDDI, XGBoostDDI
│   ├── models_gnn.py                          # Custom PyG SiameseMolecularGNN (GIN & GATv2), HybridEnsembleScorer
│   ├── recommender.py                         # ATC-constrained safer alternative search & full-regimen re-scoring
│   ├── guardrails.py                          # WHO ATC duplicate-therapy rules + Double Metaphone/Levenshtein LASA
│   ├── explainability.py                      # RDKit bitInfo TreeSHAP & GATv2 atom-attention 2D SVG highlighter
│   └── evaluate.py                            # AUPRC, AUROC, Recall@5%/10%FPR, Macro-F1, ECE, Brier, Platt/Temp
├── app/
│   └── streamlit_app.py                       # Interactive prescription risk graph, SVG XAI & swap simulator UI
└── tests/                                     # Pytest TDD unit & contract test suite
```

---

## 3. Quickstart (`uv`)

This repository uses [`uv`](https://docs.astral.sh/uv/) exclusively for fast, reproducible dependency management (local CPU PyTorch index for lightweight testing and $<2\text{ s}$ Streamlit inference).

```bash
# 1. Install all runtime and dev dependencies into .venv
uv sync --dev

# 2. Run the full unit & contract test suite
uv run pytest -v

# 3. Run linting checks
uv run ruff check src app tests

# 4. Launch the interactive Streamlit clinical decision-support prototype
uv run streamlit run app/streamlit_app.py
```

### Running the Reproducible Analysis Notebooks

Once Kaggle GPU artifacts are placed under `artifacts/`, open and run the three notebooks in order:
1. `notebooks/01_eda_and_cold_splits.ipynb` — DDInter severity distribution, log-log degree power-law curve, SMILES/ATC/Murcko scaffold coverage, and programmatic zero-leakage assertions.
2. `notebooks/02_baselines_shap_and_calibration.ipynb` — Complete $S_0/S_1/S_2$ comparison table, Drug-Degree hub collapse on $S_2$, PU negative-sampling ablation, warm-vs-cold reliability diagrams, PyTDC DrugBank DDI benchmark, and *Warfarin + Aspirin* RDKit TreeSHAP/GATv2 SVGs.
3. `notebooks/03_error_analysis_s1_s2.ipynb` — Structured clinical & cheminformatics post-mortem on 5 False Positives and 5 False Negatives across $S_1$ and $S_2$ with 2D molecular structure cards.

---

## 4. Reproducing Full GPU Training on Kaggle

Per [ADR-0001](docs/adr/0001-kaggle-gpu-training-boundary.md), full-scale training on ~236k DDInter pairs + PyTDC DrugBank DDI runs **strictly on Kaggle GPU** (`NvidiaTeslaT4`). **CPU training on Kaggle is strictly forbidden**: the first executable statement of `kaggle_pipeline/run_pipeline.py` asserts `torch.cuda.is_available()` and aborts immediately if CUDA is unavailable (zero silent CPU fallback).

```bash
# 1. Push the Kaggle GPU kernel (enable_gpu: true, enable_internet: true in kernel-metadata.json)
kaggle kernels push -p kaggle_pipeline --accelerator NvidiaTeslaT4

# 2. Monitor kernel status until complete
kaggle kernels status samiternity/imep-gpu-training-pipeline

# 3. Download exported models and benchmark artifacts into local artifacts/
kaggle kernels output samiternity/imep-gpu-training-pipeline -p artifacts
```

*(Note: Ensure the companion code dataset `samiternity/imep-src-code` containing `src/` is synced on Kaggle and `montassarba/drug-drug-interactions-database-ddinter` is attached as configured in `kaggle_pipeline/kernel-metadata.json`.)*

---

## 5. Clinical Sanity Scenarios (4 Curated Presets)

All four qualitative clinical test cases are pre-loaded in `app/streamlit_app.py` for live viva demonstration:

| # | Preset Regimen | Primary Safety Layer Triggered | Expected Clinical Output |
| :--- | :--- | :--- | :--- |
| **1** | **Warfarin + Aspirin** | Severity-Aware DDI + XAI + Recommender | Flags **Major** bleeding DDI, highlights coumarin/salicylate substructures via RDKit `bitInfo` TreeSHAP SVGs, and recommends safer analgesic substitute (e.g., **Acetaminophen**, noting hepatic dose limits). |
| **2** | **Sildenafil + Nitroglycerin** | Severity-Aware DDI | Flags **Major** life-threatening hypotension DDI (nitrate + PDE5 inhibitor synergy). |
| **3** | **Ibuprofen + Naproxen** | WHO ATC Duplicate-Therapy Guardrail | Flags **Duplicate Therapy** (both share WHO ATC Level-4 `M01AE` — propionic acid derivative NSAIDs). |
| **4** | **Hydralazine + Hydroxyzine** | ISMP LASA Phonetic Guardrail | Triggers **LASA Name-Confusion Warning** via curated ISMP list + Double Metaphone / normalized Levenshtein matching. |

---

## 6. Benchmark Summary (S0 / S1 / S2)

> **Verified Kaggle GPU Run (`samiternity/imep-gpu-training-pipeline`, v2):** Executed on **NVIDIA Tesla T4 x2** (`CUDA count=2`, `PyTorch 2.11.0+cu130`, `SEED = 42`, runtime `1094.3s`). All trained checkpoints, split Parquets, calibration audits, and error-analysis tables are committed under `artifacts/` (`5.66 MB` total).

### Primary DDInter Benchmark (Uniform 1:1 PU Negatives, 78,703 pairs / 1,267 SMILES-valid drugs)

| Model | S0 AUPRC | S1 AUPRC | S2 AUPRC | S0 AUROC | S2 AUROC | S2 Recall@5%FPR | S2 Macro-F1 | S2 Major-Recall | S0 ECE (Cal) | S2 ECE (Cal) | S2 Brier (Cal) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DrugDegreeBaseline** | 0.8429 | 0.7291 | 0.5000 | 0.8592 | 0.5000 | 0.0000 | 0.2896 | 0.0000 | 0.4962 | 0.2436 | 0.3093 |
| **LogisticRegression (L2)** | 0.8081 | 0.6580 | 0.5385 | 0.8485 | 0.5451 | 0.0571 | 0.3843 | 0.3610 | 0.1814 | 0.0718 | 0.2599 |
| **RandomForest** | 0.8762 | 0.7890 | **0.6869** | 0.8823 | **0.7014** | **0.1891** | 0.4936 | 0.1986 | **0.0404** | 0.0992 | **0.2293** |
| **XGBoost (GPU)** | 0.8849 | 0.7850 | 0.6530 | 0.8941 | 0.6625 | 0.1599 | 0.4956 | 0.2816 | 0.0553 | 0.1183 | 0.2470 |
| **SiameseGIN (PyG GPU)** | **0.9232** | 0.7670 | 0.6158 | **0.9296** | 0.6340 | 0.1129 | 0.4536 | **0.3646** | 0.0963 | 0.1373 | 0.2593 |
| **SiameseGATv2 (PyG GPU)** | 0.8496 | 0.7437 | 0.6242 | 0.8652 | 0.6366 | 0.1286 | 0.4219 | 0.2491 | 0.0580 | 0.1088 | 0.2535 |
| **HybridEnsemble (0.65 XGB + 0.35 GATv2)** | 0.8885 | **0.7906** | 0.6626 | 0.8986 | 0.6724 | 0.1612 | **0.5167** | 0.2563 | 0.0786 | 0.1038 | 0.2395 |

### PU Negative-Sampling Ablation (`artifacts/ablation_neg_sampling.json`)

| Sampling Regime | DrugDegreeBaseline (S0 / S1 / S2 AUPRC) | XGBoost (S0 / S1 / S2 AUPRC) |
| :--- | :---: | :---: |
| **Uniform 1:1** | 0.8496 / 0.7262 / 0.5000 | 0.8784 / 0.7744 / 0.6399 |
| **Uniform 1:3** | 0.6717 / 0.4831 / 0.2500 | 0.7347 / 0.5594 / 0.3859 |
| **Degree-Matched 1:1** | 0.5819 / 0.5706 / 0.5000 | **0.7844** / **0.6994** / **0.6333** |
| **Degree-Matched 1:3** | 0.3278 / 0.3520 / 0.2500 | **0.5567** / **0.4868** / **0.3749** |

### Option A: Secondary PyTDC DrugBank DDI Benchmark (191,392 pairs / 1,705 drugs)

| Model | S0 AUPRC | S1 AUPRC | S2 AUPRC | S0 AUROC | S1 AUROC | S2 AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DrugDegreeBaseline** | 0.8800 | 0.7443 | 0.5000 | 0.8905 | 0.7780 | 0.5000 |
| **XGBoost (GPU)** | 0.8879 | 0.7914 | **0.6993** | 0.8978 | 0.8042 | **0.7023** |
| **SiameseGIN (PyG GPU)** | **0.9231** | **0.8099** | 0.6948 | **0.9278** | **0.8115** | 0.6883 |

---

## 7. Academic & Clinical Disclaimer

> **FOR ACADEMIC RESEARCH & EDUCATIONAL DEMONSTRATION ONLY.**  
> Intelligent Medication Error Prevention (IMEP) is a university Machine Learning Lab prototype and is **not** a certified medical device, clinical decision-support system, or substitute for professional medical or pharmaceutical judgment. Model predictions reflect Positive-Unlabeled (PU) statistical approximations over open biochemical datasets (DDInter, PyTDC DrugBank, WHO ATC, ISMP) and may contain false positives or false negatives, especially for unseen cold-start ($S_1 / S_2$) chemical scaffolds. Never use outputs from this repository to guide real-world prescribing or patient care.
