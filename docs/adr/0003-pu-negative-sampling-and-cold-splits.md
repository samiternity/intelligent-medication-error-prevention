# ADR-0003: Positive-Unlabeled Negative Sampling and Leakage-Free Cold Splits

- **Status:** Accepted
- **Date:** 2026-12-15

## Context

Random edge splitting leaks identical drugs across train and test sets, allowing popularity-based heuristics to achieve inflated AUROC without learning chemical structure. DDI databases only enumerate confirmed positives, creating a Positive-Unlabeled (PU) learning regime.

## Decision

1. Unique catalog drugs are partitioned deterministically (`seed=42`) into disjoint sets `D_train` (70%), `D_val` (15%), and `D_test` (15%).
2. Evaluation separates test performance into three regimes:
   - `S0` (Warm-Start): held-out pairs with both drugs in `D_train`.
   - `S1` (Half-Cold): pairs with one drug in `D_train` and one in `D_test`.
   - `S2` (Full-Cold): pairs with both drugs in `D_test`.
3. PU negatives are sampled strictly within each split's allowed drug pool, excluding all known positive edges, supporting both `uniform` and `degree_matched` sampling at `1:1` and `1:3` negative-to-positive ratios.
4. A `DrugDegreeBaseline` is always evaluated alongside structural models to expose popularity bias on `S0` vs. inductive generalization on `S1`/`S2`.
