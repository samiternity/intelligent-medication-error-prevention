# Coding Standards

1. **Reproducibility:** Pin global random seed (`SEED = 42`) across Python `random`, `numpy`, `torch`, and `sklearn` / `xgboost` estimators. Never rely on implicit non-deterministic set iteration order when constructing splits or pairs.
2. **Strict Order Invariance:** Any pairwise feature constructor or model scoring function must guarantee `f(A, B) == f(B, A)` within floating-point tolerance (`atol=1e-6`).
3. **Zero Cross-Split Leakage:** Never fit scalers, calibrators, encoders, or degree tables on validation or test splits. Negative sampling must strictly exclude all known positives and respect each split's drug partition ($\mathcal{D}_{\text{train}}, \mathcal{D}_{\text{val}}, \mathcal{D}_{\text{test}}$).
4. **Probability vs. Severity Separation:** Never conflate binary interaction probability $P(\text{DDI})$ with clinical Severity Tier (`Minor`/`Moderate`/`Major`). Always expose both plus the composite Risk Index.
5. **Typed Public Seams:** All public functions and dataclasses in `src/` must carry full Python 3.10+ type annotations and concise docstrings.
6. **Deep Modules & Clean Seams:** Keep business logic inside `src/` modules behind small, testable public interfaces. `app/streamlit_app.py` and notebooks must orchestrate `src/` rather than duplicating ML or chemical logic.
7. **Modern Stack Only:** Use PyTorch 2.x, PyTorch Geometric >= 2.5, RDKit >= 2023.09, XGBoost >= 2.0, SHAP >= 0.45, Streamlit >= 1.32. Never introduce legacy wrappers (`chemicalx`, `torchdrug`).
8. **Kaggle GPU Guard:** Kaggle training scripts must assert `torch.cuda.is_available()` before training begins; silent CPU fallback on Kaggle is forbidden.
9. **Lint & Tests:** Code must pass `uv run ruff check src app tests` and `uv run pytest -v` with zero failures.
