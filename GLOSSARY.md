# Domain Glossary

Canonical terms for **Intelligent Medication Error Prevention (IMEP)**. Use these exact terms across code, tests, docs, issues, and UI.

- **Regimen**: An unordered set of 2 to 5 prescribed medications submitted for safety screening (producing $\binom{n}{2}$ unordered drug pairs).
- **Drug Pair (`Pair`)**: An unordered medication pair $(A, B)$ canonicalized as $(\min(A, B), \max(A, B))$ where $A \neq B$. Every feature vector and model prediction must be strictly order-invariant: $f(A, B) = f(B, A)$.
- **Drug Catalog**: The unified, cached reference table mapping each drug to its canonical name, DDInter ID, canonical RDKit SMILES, WHO ATC codes (Levels 1–5), training split assignment, and training interaction degree.
- **Severity Tier**: Clinical severity label from DDInter mapped to integer classes: `Minor` (0), `Moderate` (1), `Major` (2). Distinct from interaction probability.
- **Risk Index**: Scalar score in $[0, 1]$ combining calibrated interaction probability $P(\text{DDI} \mid A, B)$ with expected clinical severity weight:
  $$\text{RiskIndex}(A, B) = P(\text{DDI} \mid A, B) \times \left(0.25\,P(\text{Minor}) + 0.60\,P(\text{Moderate}) + 1.00\,P(\text{Major})\right)$$
- **Warm-Start ($S_0$)**: Evaluation regime where both drugs belong to $\mathcal{D}_{\text{train}}$ but the pair $(u, v)$ was held out from $\mathcal{E}_{\text{train}}$.
- **Half-Cold ($S_1$)**: Evaluation regime where exactly one drug belongs to $\mathcal{D}_{\text{train}}$ and the other belongs to unseen $\mathcal{D}_{\text{test}}$.
- **Full-Cold ($S_2$)**: Evaluation regime where both drugs belong to unseen $\mathcal{D}_{\text{test}}$.
- **Positive-Unlabeled (PU) Negative**: An unobserved pair $(u, v) \notin \mathcal{E}_{\text{pos}}$ sampled strictly within a split's allowed drug pool. Evaluated in two modes: **Uniform** and **Degree-Matched** (matching node degree distribution to neutralize hub memorization).
- **ATC Duplicate Therapy**: Two distinct drugs in a Regimen sharing the same WHO ATC Level-4 (5-character chemical subgroup, e.g., `M01AE`) or Level-3 (4-character pharmacological subgroup) prefix.
- **LASA Risk**: Look-Alike Sound-Alike dispensing confusion risk identified via curated ISMP confused pairs and/or high Double Metaphone + normalized Levenshtein similarity.
- **ATC Substitute**: A candidate replacement drug $B'$ sharing the offending drug $B$'s ATC Level-4 (or fallback Level-3 / analgesic therapeutic) class, ranked by full-regimen $\Delta\text{Risk}$ after re-scoring every pair $(C_i, B')$.
- **Calibration Drift**: The change in Expected Calibration Error (ECE) and Brier Score between Warm-Start ($S_0$) and Cold-Start ($S_1/S_2$) regimes, audited before and after Platt/temperature scaling.
