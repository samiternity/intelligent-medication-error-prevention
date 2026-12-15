"""Cold-start S0/S1/S2 dataset splitting and Positive-Unlabeled (PU) negative sampling."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src import SEED

logger = logging.getLogger(__name__)

_SPLIT_NAMES: tuple[str, ...] = ("train_pos", "val_pos", "s0_pos", "s1_pos", "s2_pos")


@dataclass
class ColdSplitBundle:
    """Leakage-free cold-start drug partitions, split positives, and train-only node degrees."""

    train_pos: pd.DataFrame
    val_pos: pd.DataFrame
    s0_pos: pd.DataFrame
    s1_pos: pd.DataFrame
    s2_pos: pd.DataFrame
    train_drugs: set[str]
    val_drugs: set[str]
    test_drugs: set[str]
    train_degrees: dict[str, int]


def canonicalize_pair(drug_a: str, drug_b: str) -> tuple[str, str]:
    """Return the canonical lexicographically ordered drug pair ``(min(a, b), max(a, b))``."""
    return (drug_a, drug_b) if drug_a <= drug_b else (drug_b, drug_a)


def _canonicalize_positive_frame(ddi_df: pd.DataFrame) -> pd.DataFrame:
    """Canonicalize unordered pairs, drop self-loops, and sort deterministically."""
    if "drug_a" not in ddi_df.columns or "drug_b" not in ddi_df.columns:
        raise ValueError("ddi_df must contain 'drug_a' and 'drug_b' columns.")

    df = ddi_df.copy()
    df["drug_a"] = df["drug_a"].astype(str).str.strip()
    df["drug_b"] = df["drug_b"].astype(str).str.strip()
    df = df[df["drug_a"] != df["drug_b"]].copy()

    swap_mask = df["drug_a"] > df["drug_b"]
    if swap_mask.any():
        swapped_a = df.loc[swap_mask, "drug_b"].copy()
        swapped_b = df.loc[swap_mask, "drug_a"].copy()
        df.loc[swap_mask, "drug_a"] = swapped_a
        df.loc[swap_mask, "drug_b"] = swapped_b

        if "ddinter_id_a" in df.columns and "ddinter_id_b" in df.columns:
            swapped_id_a = df.loc[swap_mask, "ddinter_id_b"].copy()
            swapped_id_b = df.loc[swap_mask, "ddinter_id_a"].copy()
            df.loc[swap_mask, "ddinter_id_a"] = swapped_id_a
            df.loc[swap_mask, "ddinter_id_b"] = swapped_id_b

    if "severity_idx" in df.columns:
        df = df.sort_values(
            by=["drug_a", "drug_b", "severity_idx"],
            ascending=[True, True, False],
            kind="mergesort",
        )
    else:
        df = df.sort_values(by=["drug_a", "drug_b"], kind="mergesort")

    df = df.drop_duplicates(subset=["drug_a", "drug_b"], keep="first")
    return df.sort_values(by=["drug_a", "drug_b"], kind="mergesort").reset_index(drop=True)


def build_cold_splits(
    ddi_df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    s0_holdout_ratio: float = 0.15,
    seed: int = SEED,
) -> ColdSplitBundle:
    """Partition unique drugs into disjoint train/val/test pools and construct S0/S1/S2 splits."""
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}")
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in [0, 1), got {val_ratio}")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be strictly less than 1.0")
    if not (0.0 <= s0_holdout_ratio < 1.0):
        raise ValueError(f"s0_holdout_ratio must be in [0, 1), got {s0_holdout_ratio}")

    df = _canonicalize_positive_frame(ddi_df)
    all_drugs = sorted(set(df["drug_a"]).union(set(df["drug_b"])))
    n_drugs = len(all_drugs)
    if n_drugs < 3:
        raise ValueError(f"Need at least 3 unique drugs for cold splits, got {n_drugs}")

    rng = np.random.default_rng(seed)
    shuffled_drugs = [all_drugs[i] for i in rng.permutation(n_drugs)]

    n_train = max(1, int(n_drugs * train_ratio))
    n_val = int(n_drugs * val_ratio)
    if val_ratio > 0.0 and n_val == 0 and n_drugs - n_train >= 2:
        n_val = 1
    if n_train + n_val >= n_drugs:
        n_val = max(0, n_drugs - n_train - 1)

    train_drugs = set(shuffled_drugs[:n_train])
    val_drugs = set(shuffled_drugs[n_train : n_train + n_val])
    test_drugs = set(shuffled_drugs[n_train + n_val :])

    in_train_a = df["drug_a"].isin(train_drugs)
    in_train_b = df["drug_b"].isin(train_drugs)
    in_val_a = df["drug_a"].isin(val_drugs)
    in_val_b = df["drug_b"].isin(val_drugs)
    in_test_a = df["drug_a"].isin(test_drugs)
    in_test_b = df["drug_b"].isin(test_drugs)

    train_all_df = df.loc[in_train_a & in_train_b].reset_index(drop=True)
    val_pos = df.loc[(in_val_a | in_val_b) & (~in_test_a) & (~in_test_b)].reset_index(drop=True)
    s1_pos = df.loc[(in_train_a & in_test_b) | (in_test_a & in_train_b)].reset_index(drop=True)
    s2_pos = df.loc[in_test_a & in_test_b].reset_index(drop=True)

    # Deterministically split train-pool pairs into train_pos and warm-start held-out s0_pos.
    n_train_all = len(train_all_df)
    if n_train_all == 0 or s0_holdout_ratio == 0.0:
        train_pos = train_all_df.copy()
        s0_pos = train_all_df.iloc[0:0].copy()
    else:
        n_s0 = int(round(n_train_all * s0_holdout_ratio))
        if n_s0 == 0 and n_train_all >= 2:
            n_s0 = 1
        n_s0 = min(n_s0, n_train_all - 1)
        perm = rng.permutation(n_train_all)
        s0_idx = np.sort(perm[:n_s0])
        train_idx = np.sort(perm[n_s0:])
        train_pos = train_all_df.iloc[train_idx].reset_index(drop=True)
        s0_pos = train_all_df.iloc[s0_idx].reset_index(drop=True)

    # Compute node degrees strictly from train_pos ONLY (zero leakage from S0/val/S1/S2).
    train_degrees = {drug: 0 for drug in sorted(train_drugs)}
    for drug_a, drug_b in zip(train_pos["drug_a"], train_pos["drug_b"]):
        train_degrees[drug_a] += 1
        train_degrees[drug_b] += 1

    return ColdSplitBundle(
        train_pos=train_pos,
        val_pos=val_pos,
        s0_pos=s0_pos,
        s1_pos=s1_pos,
        s2_pos=s2_pos,
        train_drugs=train_drugs,
        val_drugs=val_drugs,
        test_drugs=test_drugs,
        train_degrees=train_degrees,
    )


def _compute_pool_probabilities(
    pool: list[str],
    degrees: dict[str, int],
) -> np.ndarray | None:
    """Build normalized degree-proportional sampling weights for a drug pool, or None if uniform."""
    weights = np.array([max(0, int(degrees.get(drug, 0))) for drug in pool], dtype=np.float64)
    total = float(weights.sum())
    if total <= 0.0:
        return None
    return weights / total


def _derive_degrees_from_frame(df: pd.DataFrame) -> dict[str, int]:
    """Compute endpoint frequencies directly from a positive pairs DataFrame."""
    counts: dict[str, int] = {}
    for drug_a, drug_b in zip(df["drug_a"], df["drug_b"]):
        counts[drug_a] = counts.get(drug_a, 0) + 1
        counts[drug_b] = counts.get(drug_b, 0) + 1
    return counts


def _empty_negatives_frame() -> pd.DataFrame:
    """Return a typed empty negative-pairs DataFrame."""
    return pd.DataFrame(
        {
            "drug_a": pd.Series(dtype="object"),
            "drug_b": pd.Series(dtype="object"),
            "label": pd.Series(dtype="int64"),
            "severity_idx": pd.Series(dtype="int64"),
        }
    )


def sample_negatives(
    pos_df: pd.DataFrame,
    allowed_drugs_a: list[str],
    allowed_drugs_b: list[str],
    known_positive_pairs: set[tuple[str, str]],
    ratio: int = 1,
    strategy: str = "uniform",
    drug_degrees: dict[str, int] | None = None,
    seed: int = SEED,
) -> pd.DataFrame:
    """Sample leakage-free PU negative pairs using ``uniform`` or ``degree_matched`` weighting."""
    if strategy not in {"uniform", "degree_matched"}:
        raise ValueError(f"Unsupported sampling strategy: {strategy!r}")
    if ratio < 1:
        raise ValueError(f"ratio must be >= 1, got {ratio}")

    n_target = len(pos_df) * ratio
    if n_target == 0:
        return _empty_negatives_frame()

    pool_a = sorted(set(allowed_drugs_a))
    pool_b = sorted(set(allowed_drugs_b))
    if not pool_a or not pool_b:
        return _empty_negatives_frame()

    forbidden: set[tuple[str, str]] = {
        canonicalize_pair(str(a), str(b)) for a, b in known_positive_pairs
    }
    if "drug_a" in pos_df.columns and "drug_b" in pos_df.columns:
        for a, b in zip(pos_df["drug_a"], pos_df["drug_b"]):
            forbidden.add(canonicalize_pair(str(a), str(b)))
    rng = np.random.default_rng(seed)

    probs_a: np.ndarray | None = None
    probs_b: np.ndarray | None = None
    if strategy == "degree_matched":
        degree_source = (
            drug_degrees if drug_degrees is not None else _derive_degrees_from_frame(pos_df)
        )
        probs_a = _compute_pool_probabilities(pool_a, degree_source)
        probs_b = _compute_pool_probabilities(pool_b, degree_source)

    sampled: set[tuple[str, str]] = set()
    stalled_rounds = 0
    max_stalled_rounds = 25
    total_rounds = 0
    max_total_rounds = 200
    n_a = len(pool_a)
    n_b = len(pool_b)

    while (
        len(sampled) < n_target
        and stalled_rounds < max_stalled_rounds
        and total_rounds < max_total_rounds
    ):
        total_rounds += 1
        remaining = n_target - len(sampled)
        batch_size = min(max(remaining * 4, 512), 250_000)

        idx_a = (
            rng.integers(0, n_a, size=batch_size)
            if probs_a is None
            else rng.choice(n_a, size=batch_size, p=probs_a)
        )
        idx_b = (
            rng.integers(0, n_b, size=batch_size)
            if probs_b is None
            else rng.choice(n_b, size=batch_size, p=probs_b)
        )

        before = len(sampled)
        for ia, ib in zip(idx_a.tolist(), idx_b.tolist()):
            drug_u = pool_a[ia]
            drug_v = pool_b[ib]
            if drug_u == drug_v:
                continue
            pair = canonicalize_pair(drug_u, drug_v)
            if pair in forbidden or pair in sampled:
                continue
            sampled.add(pair)
            if len(sampled) >= n_target:
                break

        if len(sampled) == before:
            stalled_rounds += 1
        else:
            stalled_rounds = 0

    # Deterministic exact fallback for small/dense candidate spaces if rejection sampling stalled.
    if len(sampled) < n_target and n_a * n_b <= 500_000:
        remaining_candidates: list[tuple[str, str]] = []
        seen_candidates: set[tuple[str, str]] = set()
        for drug_u in pool_a:
            for drug_v in pool_b:
                if drug_u == drug_v:
                    continue
                pair = canonicalize_pair(drug_u, drug_v)
                if pair in forbidden or pair in sampled or pair in seen_candidates:
                    continue
                seen_candidates.add(pair)
                remaining_candidates.append(pair)

        remaining_candidates.sort()
        need = min(n_target - len(sampled), len(remaining_candidates))
        if need > 0:
            chosen = rng.choice(len(remaining_candidates), size=need, replace=False)
            for idx in chosen.tolist():
                sampled.add(remaining_candidates[idx])

    if len(sampled) < n_target:
        logger.warning(
            "Requested %d %s negatives but only %d valid unobserved pairs exist in pool.",
            n_target,
            strategy,
            len(sampled),
        )

    ordered_pairs = sorted(sampled)
    return pd.DataFrame(
        {
            "drug_a": [pair[0] for pair in ordered_pairs],
            "drug_b": [pair[1] for pair in ordered_pairs],
            "label": np.zeros(len(ordered_pairs), dtype=np.int64),
            "severity_idx": np.full(len(ordered_pairs), -1, dtype=np.int64),
        }
    )


def assemble_split_dataset(pos_df: pd.DataFrame, neg_df: pd.DataFrame) -> pd.DataFrame:
    """Combine positives (label=1) and negatives (label=0) and shuffle deterministically."""
    pos_part = pos_df.copy()
    pos_part["label"] = np.int64(1)
    if "severity_idx" not in pos_part.columns:
        pos_part["severity_idx"] = np.int64(-1)
    else:
        pos_part["severity_idx"] = pos_part["severity_idx"].astype(np.int64)

    neg_part = neg_df.copy()
    neg_part["label"] = np.int64(0)
    neg_part["severity_idx"] = np.int64(-1)

    for col in pos_part.columns:
        if col not in neg_part.columns:
            neg_part[col] = "None" if col == "severity_label" else ""

    core_cols = ["drug_a", "drug_b", "label", "severity_idx"]
    extra_cols = [col for col in pos_part.columns if col not in core_cols]
    ordered_cols = core_cols + extra_cols

    combined = pd.concat(
        [pos_part[ordered_cols], neg_part[ordered_cols]],
        ignore_index=True,
    )
    combined["label"] = combined["label"].astype(np.int64)
    combined["severity_idx"] = combined["severity_idx"].astype(np.int64)

    if len(combined) <= 1:
        return combined.reset_index(drop=True)

    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(combined))
    return combined.iloc[order].reset_index(drop=True)


def save_splits(bundle: ColdSplitBundle, output_dir: Path) -> None:
    """Persist a ``ColdSplitBundle`` as Parquet tables plus JSON drug/degree metadata."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for name in _SPLIT_NAMES:
        df: pd.DataFrame = getattr(bundle, name)
        df.to_parquet(out_path / f"{name}.parquet", index=False)

    metadata = {
        "train_drugs": sorted(bundle.train_drugs),
        "val_drugs": sorted(bundle.val_drugs),
        "test_drugs": sorted(bundle.test_drugs),
        "train_degrees": {k: int(v) for k, v in sorted(bundle.train_degrees.items())},
    }
    (out_path / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def load_splits(output_dir: Path) -> ColdSplitBundle:
    """Reload a persisted ``ColdSplitBundle`` from ``output_dir``."""
    in_path = Path(output_dir)
    frames = {name: pd.read_parquet(in_path / f"{name}.parquet") for name in _SPLIT_NAMES}
    metadata = json.loads((in_path / "metadata.json").read_text(encoding="utf-8"))

    return ColdSplitBundle(
        train_pos=frames["train_pos"],
        val_pos=frames["val_pos"],
        s0_pos=frames["s0_pos"],
        s1_pos=frames["s1_pos"],
        s2_pos=frames["s2_pos"],
        train_drugs=set(metadata["train_drugs"]),
        val_drugs=set(metadata["val_drugs"]),
        test_drugs=set(metadata["test_drugs"]),
        train_degrees={str(k): int(v) for k, v in metadata["train_degrees"].items()},
    )
