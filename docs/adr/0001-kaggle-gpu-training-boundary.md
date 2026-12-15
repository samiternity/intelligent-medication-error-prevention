# ADR-0001: Kaggle GPU Training Boundary

- **Status:** Accepted
- **Date:** 2026-12-15

## Context

The local workstation has 4 CPU cores, 7.6 GiB RAM, and no GPU, while the project trains XGBoost, Random Forest, and multi-layer PyTorch Geometric Siamese GNNs (GIN and GATv2) on ~236k DDInter pairs plus a secondary PyTDC DrugBank DDI benchmark.

## Decision

1. All full-scale pipeline training runs execute on Kaggle GPU (`--accelerator NvidiaTeslaT4`, `"enable_gpu": true`, `"enable_internet": true`).
2. Kaggle CPU training is strictly prohibited. The Kaggle pipeline entrypoint asserts `torch.cuda.is_available()` as its first runtime check and aborts immediately if CUDA is unavailable.
3. Local development runs unit tests, linting, and Streamlit inference on CPU (`uv` environment with `pytorch-cpu` index) using compact exported artifacts downloaded from Kaggle (`artifacts/`).
4. Local Streamlit inference must complete full 2–5 drug screening + ATC swap search + RDKit SVG rendering in under 2.0 seconds on CPU.
