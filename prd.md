# Product Requirements Document (PRD): Intelligent Medication Error Prevention

| Field | Details |
| :--- | :--- |
| **Project Title** | Intelligent Medication Error Prevention |
| **Course** | Machine Learning Lab (5th Semester, BS Artificial Intelligence) |
| **Author** | Sami Ullah (02-136242-013) & Faizan Raza (02-136242-014) |
| **Instructor** | Sir Ahsan |
| **Date** | December 15, 2026 |
| **Status** | Approved for Implementation |

---

## 1. Brief Overview

**Intelligent Medication Error Prevention** is an end-to-end, self-contained machine learning clinical decision-support prototype designed to detect, explain, and actively mitigate high-risk medication errors before a prescription is dispensed. 

Moving beyond simple pairwise Drug-Drug Interaction (DDI) lookups, the system accepts a multi-drug regimen ($2$ to $5$ medications) and executes a multi-layered safety pipeline:
1. **DDI Severity & Risk Prediction:** Predicts both interaction likelihood and clinical severity (**Minor / Moderate / Major**) using symmetric molecular representations (ECFP4 fingerprints and molecular graphs) trained on modern PyTorch 2.x / PyTorch Geometric pipelines.
2. **Safer Alternative Recommendation (Active Prevention):** When a high-risk interaction is detected, the system searches the offending drug's WHO ATC therapeutic class for clinically equivalent substitutes, re-scores the entire prescription, and recommends the lowest-risk alternative.
3. **Deterministic & Phonetic Guardrails:** Flags duplicate therapeutic classes (ATC level-3/level-4 overlap) and screens for Look-Alike Sound-Alike (LASA) dispensing errors using phonetic and character-level similarity against ISMP confused drug name lists.
4. **Leakage-Free Rigor & Substructure Explainability:** Evaluates generalization across Warm-Start ($S_0$), Half-Cold ($S_1$), and Full-Cold ($S_2$) drug splits, benchmarks against a Drug-Degree popularity baseline, calibrates probabilities across distribution shifts, and renders RDKit 2D molecular SVG substructure highlights via an interactive Streamlit interface.

---

## 2. Problem Statement & Motivation

Preventable medication errors—driven by unrecognized Drug-Drug Interactions (DDIs), therapeutic duplication, and Look-Alike Sound-Alike (LASA) confusion—are a primary source of adverse drug events in polypharmacy regimens.

- **Static rule tables fail on novel combinations:** Traditional clinical databases only flag cataloged pairs and cannot generalize to newly approved drugs or complex multi-drug regimens.
- **Detection without prevention causes alert fatigue:** Simply warning a prescriber that two drugs interact without suggesting a safer in-class alternative or distinguishing minor from life-threatening severity leads to high alert-override rates.
- **Methodological flaws in standard student ML baselines:** Most academic DDI prototypes suffer from severe data leakage (evaluating on random pair splits where identical drugs appear in both train and test sets), omit explicit negative-sampling definitions, conflate interaction probability with clinical severity, and rely on deprecated wrapper libraries (`chemicalx`) that obscure core ML engineering.

This project solves both the clinical workflow gap (active safer-alternative recommendation + LASA screening) and the machine learning rigor gap ($S_0/S_1/S_2$ cold-start evaluation, degree-bias baselines, calibration analysis, and custom PyTorch modeling).

---

## 3. Goals & Non-Goals

### Goals
- **Severity-Aware Pairwise DDI Modeling:** Predict DDI probability and clinical severity tier (**Minor / Moderate / Major**) for any $2$–$5$ drug prescription while enforcing strict order invariance: $f(A, B) = f(B, A)$.
- **Active Error Prevention:** Automatically propose and rank safer intra-class therapeutic substitutes when a Major/High-risk DDI or duplicate therapy is flagged.
- **LASA Name-Confusion Guardrail:** Detect high-risk phonetic/orthographic drug name similarity (e.g., *Hydralazine* vs. *Hydroxyzine*) to prevent dispensing mix-ups.
- **Zero-Leakage Benchmarking:** Evaluate classical ML models (Logistic Regression, Random Forest, XGBoost) and a custom PyTorch Geometric Siamese GNN (`GIN` / `GATv2`) against a **Drug-Degree Baseline** across $S_0$ (Warm), $S_1$ (Half-Cold), and $S_2$ (Full-Cold) splits.
- **Substructure Explainability & Calibration:** Trace SHAP feature attributions and GNN attention weights back to exact `RDKit` atom environments, and evaluate probability calibration under warm-to-cold distribution shift.
- **Viva-Ready Interactive Demo:** Deliver a clean, reproducible codebase and a multi-panel Streamlit application capable of real-time inference ($<2\text{ s}$) and live clinical case walkthroughs.

### Non-Goals
- **Not a certified medical device:** Outputs are strictly for academic research and ML lab evaluation, not real-world clinical prescribing.
- **No restricted EHR dependencies:** Operates on open biochemical and pharmacological datasets without requiring PhysioNet/MIMIC credentialing.
- **No pill computer-vision/OCR in v1:** Accepts structured drug names or canonical SMILES strings; visual pill recognition is out of scope.

---

## 4. Target Users & User Stories

| User Role | Need | Acceptance Criteria |
| :--- | :--- | :--- |
| **Simulated Prescriber / Pharmacist** | Screen a $2$–$5$ drug prescription for DDIs, duplicate classes, and LASA name risks, and find safer substitutes. | Enters drug names in the UI and receives an interactive prescription risk graph, severity breakdown, substructure highlights, and ranked safer alternatives in $<2\text{ seconds}$. |
| **ML Lab Evaluator / Instructor** | Audit genuine ML engineering: custom PyTorch implementation, negative sampling, $S_0/S_1/S_2$ ablation, degree baseline, calibration, and error analysis. | Can inspect clean modular `src/` code, the $S_0/S_1/S_2$ comparison table, warm-vs-cold reliability diagrams, failure-case error analysis, and live test cases. |
| **Student Developer** | Train, reproduce, and present all experiments reliably on standard university GPU/Colab hardware without legacy dependency deadlocks. | Full pipeline runs end-to-end on Python 3.10+ and PyTorch 2.x with deterministic seeds (`42`) and automated data fetchers. |

---

## 5. Data Specification, Negative Sampling & Splitting Strategy

### Primary Datasets
1. **DDInter (Primary Severity-Labeled DDI Dataset):** ~236,834 clinically curated DDI records across ~1,833 drugs with explicit severity annotations (**Major**, **Moderate**, **Minor**), interaction mechanisms, and management notes.
2. **PyTDC DrugBank DDI (`tdc.multi_pred.DDI`, Secondary Benchmark):** 191,808 interacting drug pairs across 86 fine-grained pharmacological interaction types, mapped to canonical SMILES via PubChem/RDKit.
3. **WHO ATC Classification & DrugBank/ChEMBL Drug Catalog:** Hierarchical ATC codes (Levels 1–5) and canonical SMILES for candidate therapeutic substitute lookup and duplicate-therapy checks.
4. **ISMP Confused Drug Names List:** Curated reference list of known Look-Alike Sound-Alike (LASA) medication pairs for phonetic/orthographic screening.

### Negative Sampling & Positive-Unlabeled (PU) Framing
Because biomedical DDI databases record confirmed interactions rather than exhaustive proofs of non-interaction, training pairs follow a Positive-Unlabeled (PU) setup:
- **Training Negative Sampling ($1:1$ and $1:3$ ratios):** Sample unobserved pairs $(u, v) \notin \mathcal{E}_{\text{pos}}$ strictly within each split's allowed drug pool to prevent cross-split leakage.
- **Degree-Matched vs. Uniform Negatives:** Evaluate sensitivity between uniform random negatives and degree-matched negatives (matching node degree distributions so models cannot cheat by memorizing high-degree "hub" drugs like Warfarin).

### Symmetric Feature Engineering Pipeline
1. **SMILES Sanitization & Canonicalization:** Validate and canonicalize all SMILES via `RDKit`, deduplicate symmetric pairs `(A, B)` and `(B, A)`, and log dropped records.
2. **Order-Invariant Tabular Features (Classical ML):** Compute 2048-bit Morgan fingerprints ($v_A, v_B \in \{0,1\}^{2048}$, radius $= 2$, storing `bitInfo` for exact atom provenance) and scalar physicochemical descriptors (MW, LogP, TPSA, HBD, HBA). Construct strictly symmetric pair vectors:
   $$x_{AB} = \left[\, v_A + v_B \;\middle\|\; |v_A - v_B| \;\middle\|\; v_A \odot v_B \;\middle\|\; \text{Tanimoto}(v_A, v_B) \,\right]$$
   *(Note: Using absolute difference $|v_A - v_B|$ rather than raw difference $v_A - v_B$ guarantees $x_{AB} = x_{BA}$ and avoids arbitrary vector sorting).*
3. **Molecular Graph Construction (Deep Learning):** Convert each drug's SMILES into a `PyTorch Geometric` `Data` object with atom features (atomic number, degree, formal charge, hybridization, aromaticity, chiral tag) and bond features (bond type, conjugation, ring membership).

### Leakage-Free Evaluation Splits ($S_0$, $S_1$, $S_2$)
Drugs are partitioned into disjoint sets: $\mathcal{D}_{\text{train}}$ ($70\%$), $\mathcal{D}_{\text{val}}$ ($15\%$), and $\mathcal{D}_{\text{test}}$ ($15\%$). Test evaluation is stratified into three distinct generalization regimes:

| Split Regime | Pair Definition | What It Evaluates |
| :--- | :--- | :--- |
| **$S_0$ (Warm-Start)** | $u \in \mathcal{D}_{\text{train}},\; v \in \mathcal{D}_{\text{train}},\; (u,v) \notin \mathcal{E}_{\text{train}}$ | Pair completion when both drugs are known |
| **$S_1$ (Half-Cold)** | $u \in \mathcal{D}_{\text{train}},\; v \in \mathcal{D}_{\text{test}}$ (or vice versa) | Inductive generalization to one unseen drug |
| **$S_2$ (Full-Cold)** | $u \in \mathcal{D}_{\text{test}},\; v \in \mathcal{D}_{\text{test}}$ | Pure chemical/structural generalization to two unseen drugs |

---

## 6. Functional Requirements

| ID | Requirement | Details |
| :--- | :--- | :--- |
| **FR-1** | **Automated Data & Split Pipeline** | Reproducible scripts to ingest DDInter/PyTDC, canonicalize SMILES, generate leakage-free $S_0/S_1/S_2$ splits, and output EDA diagnostics (severity distribution, drug degree power-law curve, scaffold diversity). |
| **FR-2** | **Multi-Paradigm Model Suite** | Unified PyTorch/scikit-learn training harness supporting: (1) Drug-Degree Dummy Baseline, (2) Logistic Regression, (3) Random Forest, (4) XGBoost, and (5) Custom PyG Siamese GNN (`GIN` / `GATv2`) with symmetric readout. |
| **FR-3** | **Severity-Aware Risk Scoring** | Predict both calibrated interaction probability $P(\text{DDI} \mid A, B)$ and clinical severity class (**Minor / Moderate / Major**), combining them into an actionable Risk Index rather than conflating probability with severity. |
| **FR-4** | **Safer Alternative Recommender** | For any pair flagged as **Major** (or duplicate ATC class), query candidate substitutes $B'$ sharing Drug $B$'s ATC Level-3/Level-4 therapeutic class, re-evaluate $(A, B')$ and all remaining regimen pairs $(C_i, B')$, and rank the top-3 lowest-risk alternatives with delta-risk scores. |
| **FR-5** | **Hybrid ATC & LASA Guardrails** | Deterministic rule engine flagging: (a) duplicate ATC Level-3/Level-4 classes, and (b) Look-Alike Sound-Alike (LASA) risks via Double Metaphone phonetic matching + normalized Levenshtein similarity against ISMP confused drug pairs. |
| **FR-6** | **Substructure Explainability** | Trace top XGBoost SHAP fingerprint bits via `RDKit` `bitInfo` (and GNN node-attention weights) back to specific atom radii on Drug $A$ and Drug $B$, rendering highlighted 2D molecular SVGs. |
| **FR-7** | **Calibration & Shift Audit** | Apply temperature/Platt scaling on validation predictions and plot reliability diagrams comparing calibration error on $S_0$ (warm) vs. $S_1/S_2$ (cold-start) splits. |
| **FR-8** | **Interactive Viva Web App** | Streamlit interface featuring a 2–5 drug selector, interactive network risk graph, seen/unseen ($S_0/S_1/S_2$) confidence badges, RDKit SVG substructure highlights, LASA/ATC alerts, safer-alternative swap simulator, and 4 curated clinical presets. |

---

## 7. Model Architecture & Benchmarking Plan

To avoid legacy wrapper dependencies (`chemicalx`), the deep learning model is implemented natively in **PyTorch 2.x + PyTorch Geometric**:

### Custom Siamese Molecular GNN (`SiameseGIN` / `SiameseGATv2`)
1. **Shared Graph Encoder $g_\theta(\cdot)$:** 3-layer Graph Isomorphism Network (`GINConv`) or `GATv2Conv` with BatchNorm, ReLU, Dropout ($0.2$), and residual connections, followed by global mean + max pooling to produce drug embeddings $h_A, h_B \in \mathbb{R}^d$.
2. **Symmetric Pair Interaction Head:** Combines embeddings strictly symmetrically:
   $$z_{AB} = \left[\, h_A + h_B \;\middle\|\; |h_A - h_B| \;\middle\|\; h_A \odot h_B \,\right]$$
3. **Multi-Task / Calibrated Output Head:** MLP predicting interaction probability $\hat{p}$ (binary cross-entropy with logit weighting) and severity logits $\hat{y}_{\text{sev}} \in \mathbb{R}^3$ (focal/weighted cross-entropy for Minor, Moderate, Major).

### Full Benchmarking Matrix

| Model | Paradigm | Input Representation | Role in Evaluation |
| :--- | :--- | :--- | :--- |
| **Drug-Degree Baseline** | Heuristic / Popularity | Training node degrees $\deg(A) + \deg(B)$ | Sanity lower bound to expose popularity/hub bias |
| **Logistic Regression (L2)** | Linear baseline | Symmetric ECFP4 + descriptors | Interpretable linear tabular baseline |
| **Random Forest** | Bagged ensemble | Symmetric ECFP4 + descriptors | Non-linear tabular baseline |
| **XGBoost** | Gradient boosted trees | Symmetric ECFP4 + descriptors | Strongest tabular benchmark + exact `TreeSHAP` |
| **Siamese GIN / GATv2** | Deep Graph Neural Net | Molecular atom/bond graphs (`PyG`) | End-to-end structural representation learning |

---

## 8. Evaluation Metrics & Success Criteria

Because clinical DDI deployment requires balancing patient safety (recall on Major interactions) against clinician alert fatigue (low false-positive rate), evaluation uses multi-dimensional metrics reported separately across **$S_0$, $S_1$, and $S_2$**:

- **Primary Discrimination Metric:** **AUPRC** (Area Under Precision-Recall Curve) across $S_0$, $S_1$, and $S_2$.
- **Clinical Alert-Fatigue Metric:** **Recall @ 5% FPR** and **Recall @ 10% FPR** (measures fraction of dangerous interactions caught under strict false-alarm budgets).
- **Severity Classification Metric:** **Macro-F1** and **Major-Class Recall** across Minor / Moderate / Major tiers.
- **Secondary Discrimination Metric:** **AUROC** (reported alongside AUPRC to demonstrate why AUROC overestimates performance under class imbalance).
- **Calibration Metrics:** **Expected Calibration Error (ECE)** and **Brier Score** before and after Platt/temperature scaling, explicitly comparing $S_0$ vs. $S_2$ calibration drift.
- **Qualitative Clinical Sanity Suite:** Verified pass on 4 clinical test scenarios:
  1. *Warfarin + Aspirin* $\rightarrow$ Flags **Major** bleeding DDI, highlights coumarin/salicylate substructures, recommends safer analgesic alternative (e.g., Acetaminophen, noting dose limits).
  2. *Sildenafil + Nitroglycerin* $\rightarrow$ Flags **Major** severe hypotension DDI.
  3. *Ibuprofen + Naproxen* $\rightarrow$ Flags **Duplicate Therapy** (both ATC `M01AE` propionic acid derivative NSAIDs).
  4. *Hydralazine + Hydroxyzine* $\rightarrow$ Triggers **LASA Name-Confusion Warning** in UI.

---

## 9. Non-Functional Requirements

- **Modern, Conflict-Free Environment:** Built on Python 3.10+, `PyTorch >= 2.2`, `torch_geometric >= 2.5`, `RDKit >= 2023.09`, `XGBoost >= 2.0`, `SHAP >= 0.45`, and `Streamlit >= 1.32` (zero legacy `chemicalx` or `torchdrug` pins).
- **Reproducibility:** Global seed (`42`) locked across Python, NumPy, PyTorch, and CUDA; deterministic split artifacts saved as Parquet/JSON files.
- **Inference Latency:** Full multi-drug analysis (up to 5 drugs = 10 pairs + ATC alternative search + RDKit SVG generation) executes in $<2.0\text{ seconds}$ on CPU.
- **Clinical Ethics & Transparency:** Prominent academic disclaimer banner on all UI views, plus explicit **In-Distribution ($S_0$) vs. Cold-Start ($S_1/S_2$) confidence indicators** for every entered drug.

---

## 10. Technical Stack & Repository Structure

```text
intelligent-medication-error-prevention/
├── README.md
├── PRD.md
├── requirements.txt
├── data/
│   ├── raw/                      # DDInter, PyTDC DrugBank, WHO ATC, ISMP LASA list
│   └── processed/                # Canonical SMILES, S0/S1/S2 splits, degree-matched negatives
├── notebooks/
│   ├── 01_eda_and_cold_splits.ipynb
│   ├── 02_baselines_shap_and_calibration.ipynb
│   └── 03_error_analysis_s1_s2.ipynb   # Deep-dive on 5 False Positives & 5 False Negatives
├── src/
│   ├── dataset.py                # DDInter/PyTDC loader, negative sampling, S0/S1/S2 splitter
│   ├── features.py               # RDKit canonicalization, symmetric ECFP4 + bitInfo, PyG graphs
│   ├── models_classical.py       # Degree baseline, LR, RF, XGBoost + Platt calibration
│   ├── models_gnn.py             # Custom PyTorch Geometric Siamese GIN / GATv2
│   ├── recommender.py            # ATC-constrained safer alternative search & regimen re-scoring
│   ├── guardrails.py             # ATC duplicate-therapy rules + Double Metaphone/Levenshtein LASA check
│   ├── explainability.py         # SHAP bit-to-atom RDKit SVG highlighter + GNN attention extractor
│   └── evaluate.py               # S0/S1/S2 AUPRC, Recall@5%FPR, Macro-F1, ECE, Brier Score
└── app/
    └── streamlit_app.py          # Interactive prescription safety & alternative simulator UI
```

---

## 11. Milestones & Deliverables

| Phase | Scope | Deliverable |
| :--- | :--- | :--- |
| **Phase 1: Data & Leakage-Free Splits** | Ingest DDInter + ATC + ISMP LASA data; sanitize SMILES; implement degree-matched negative sampling and $S_0/S_1/S_2$ drug splits. | `src/dataset.py`, `01_eda_and_cold_splits.ipynb` |
| **Phase 2: Classical Baselines & Guardrails** | Build Drug-Degree baseline, LR, RF, and XGBoost on symmetric features; implement ATC duplicate rules, LASA phonetic checker, and safer-alternative recommender. | `src/models_classical.py`, `src/recommender.py`, `src/guardrails.py` |
| **Phase 3: Custom PyG GNN, Calibration & XAI** | Train custom Siamese GIN/GATv2; build RDKit `bitInfo` SVG substructure highlighter; run warm-vs-cold calibration audit and 10-case error analysis. | `src/models_gnn.py`, `src/explainability.py`, `03_error_analysis_s1_s2.ipynb` |
| **Phase 4: Viva Interface & Final Report** | Build Streamlit prescription network & alternative-swap UI; validate 4 clinical presets; finalize lab report and viva defense slides. | `app/streamlit_app.py`, complete $S_0/S_1/S_2$ benchmark report |

---

## 12. Risks & Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| **Missing SMILES or ATC mappings for subset of DDInter drugs** | Reduces usable drug vocabulary | Cross-link drug names/IDs against PubChem PUG-REST and ChEMBL lookup tables with cached local resolution; log exact coverage statistics in EDA. |
| **Positive-Unlabeled (PU) noise in negative pairs** | False negatives in training labels | Evaluate across both uniform and degree-matched negative sampling; frame evaluation transparently as PU-approximated DDI discovery in viva. |
| **Calibration degradation on $S_2$ (Full-Cold) drugs** | Overconfident probability estimates on novel structures | Explicitly measure $S_0 \rightarrow S_2$ ECE drift, apply temperature scaling, and surface **Unseen Drug ($S_1/S_2$)** uncertainty badges in the Streamlit UI. |
| **GNN underperforming XGBoost on smaller cold splits** | Potential viva questioning on deep learning value | Treat empirical comparison scientifically: analyze structural inductive bias vs. ECFP4 memorization, and test a hybrid ensemble combining GNN + XGBoost probabilities. |