"""Tests for classical DDI models, severity-aware Risk Index, calibration, and S0/S1/S2 metrics."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import shap
from scipy.special import expit

from src import SEED, SEVERITY_WEIGHTS
from src.evaluate import (
    PlattCalibrator,
    RegimeCalibrator,
    TemperatureCalibrator,
    compute_risk_index,
    evaluate_binary_ddi,
    evaluate_regime,
    evaluate_severity,
    expected_calibration_error,
    extract_error_cases,
    recall_at_fpr,
)
from src.models_classical import (
    DrugDegreeBaseline,
    LogisticRegressionDDI,
    RandomForestDDI,
    XGBoostDDI,
)


def _binary_nll(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-6) -> float:
    """Compute binary negative log-likelihood (cross-entropy)."""
    p = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1.0 - eps)
    y = np.asarray(y_true, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _make_symmetric_pair_dataset(
    n_samples: int = 240,
    drug_dim: int = 8,
    seed: int = SEED,
) -> dict[str, Any]:
    """Generate synthetic symmetric drug-pair features, binary DDI labels, and 3-class severities."""
    rng = np.random.default_rng(seed)
    drug_a_vecs = rng.normal(size=(n_samples, drug_dim)).astype(np.float32)
    drug_b_vecs = rng.normal(size=(n_samples, drug_dim)).astype(np.float32)

    def combine(va: np.ndarray, vb: np.ndarray) -> np.ndarray:
        return np.concatenate([va + vb, np.abs(va - vb), va * vb], axis=1).astype(np.float32)

    x_ab = combine(drug_a_vecs, drug_b_vecs)
    x_ba = combine(drug_b_vecs, drug_a_vecs)

    # Learnable symmetric binary DDI signal
    logits = 1.4 * x_ab[:, 0] - 1.1 * x_ab[:, drug_dim] + 0.9 * x_ab[:, 2 * drug_dim]
    probs = expit(logits)
    y_bin = (rng.uniform(size=n_samples) < probs).astype(np.int64)
    # Guarantee both classes have enough examples
    y_bin[:20] = 1
    y_bin[20:40] = 0

    # 3-class severity strictly on positives (-1 on negatives)
    sev_score = x_ab[:, 1] - 0.8 * x_ab[:, drug_dim + 1]
    q1, q2 = np.quantile(sev_score[y_bin == 1], [1 / 3, 2 / 3])
    y_sev = np.full(n_samples, -1, dtype=np.int64)
    pos_mask = y_bin == 1
    y_sev[pos_mask & (sev_score <= q1)] = 0
    y_sev[pos_mask & (sev_score > q1) & (sev_score <= q2)] = 1
    y_sev[pos_mask & (sev_score > q2)] = 2

    split_train = int(n_samples * 0.6)
    split_val = int(n_samples * 0.8)
    return {
        "X_train": x_ab[:split_train],
        "y_bin_train": y_bin[:split_train],
        "y_sev_train": y_sev[:split_train],
        "X_val": x_ab[split_train:split_val],
        "y_bin_val": y_bin[split_train:split_val],
        "y_sev_val": y_sev[split_train:split_val],
        "X_test": x_ab[split_val:],
        "X_test_swapped": x_ba[split_val:],
        "y_bin_test": y_bin[split_val:],
        "y_sev_test": y_sev[split_val:],
    }


# ---------------------------------------------------------------------------
# Evaluation metrics & Risk Index tests
# ---------------------------------------------------------------------------


def test_compute_risk_index_scalar_vector_and_clipping() -> None:
    sev = np.array([0.10, 0.20, 0.70], dtype=np.float64)
    expected = 0.80 * (
        SEVERITY_WEIGHTS[0] * 0.10 + SEVERITY_WEIGHTS[1] * 0.20 + SEVERITY_WEIGHTS[2] * 0.70
    )
    scalar_risk = compute_risk_index(0.80, sev)
    assert isinstance(scalar_risk, float)
    assert scalar_risk == pytest.approx(expected, abs=1e-9)

    ddi_probs = np.array([0.5, 0.5, 0.5, 1.2, -0.1], dtype=np.float64)
    sev_matrix = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    vec_risk = compute_risk_index(ddi_probs, sev_matrix)
    assert isinstance(vec_risk, np.ndarray)
    assert vec_risk.shape == (5,)
    assert vec_risk[0] < vec_risk[1] < vec_risk[2]
    np.testing.assert_allclose(vec_risk[:3], [0.125, 0.30, 0.50], atol=1e-9)
    assert vec_risk[3] == pytest.approx(1.0, abs=1e-9)
    assert vec_risk[4] == pytest.approx(0.0, abs=1e-9)

    with pytest.raises(ValueError):
        compute_risk_index(np.array([0.5, 0.6]), np.ones((3, 3)) / 3.0)


def test_recall_at_fpr_exact_operating_points_and_degenerate() -> None:
    # 20 negatives with scores 0.00..0.95 (step 0.05), 10 positives:
    # 6 positives above all negatives (scores > 0.95), 2 between top-1 and top-2 neg, 2 below.
    y_neg_scores = np.linspace(0.0, 0.95, 20)
    y_pos_scores = np.array([0.99, 0.98, 0.97, 0.96, 0.96, 0.955, 0.92, 0.91, 0.40, 0.30])
    y_true = np.concatenate([np.zeros(20, dtype=int), np.ones(10, dtype=int)])
    y_score = np.concatenate([y_neg_scores, y_pos_scores])

    # At FPR <= 0.05 (<= 1/20 negative allowed): threshold 0.91 captures 8/10 positives and 1/20 neg (0.95)
    assert recall_at_fpr(y_true, y_score, 0.05) == pytest.approx(0.8, abs=1e-9)
    # At FPR <= 0.00 (0 negatives allowed): captures 6/10 positives
    assert recall_at_fpr(y_true, y_score, 0.0) == pytest.approx(0.6, abs=1e-9)
    # Perfect separation
    y_perf_true = np.array([0, 0, 0, 1, 1, 1])
    y_perf_score = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert recall_at_fpr(y_perf_true, y_perf_score, 0.05) == pytest.approx(1.0, abs=1e-9)
    assert recall_at_fpr(y_perf_true, y_perf_score, 0.10) == pytest.approx(1.0, abs=1e-9)

    # Degenerate single-class or empty inputs
    assert math.isnan(recall_at_fpr(np.zeros(10, dtype=int), np.linspace(0, 1, 10), 0.05))
    assert math.isnan(recall_at_fpr(np.ones(10, dtype=int), np.linspace(0, 1, 10), 0.05))
    assert math.isnan(recall_at_fpr(np.array([], dtype=int), np.array([], dtype=float), 0.05))


def test_expected_calibration_error_perfect_and_miscalibrated() -> None:
    # Perfectly calibrated: 20 samples at prob=0.25 with 5 positives, 20 at prob=0.75 with 15 positives
    y_true_perf = np.array([1] * 5 + [0] * 15 + [1] * 15 + [0] * 5, dtype=int)
    y_prob_perf = np.array([0.25] * 20 + [0.75] * 20, dtype=float)
    ece_perf, bins_perf = expected_calibration_error(y_true_perf, y_prob_perf, n_bins=15)
    assert ece_perf == pytest.approx(0.0, abs=1e-12)
    assert set(bins_perf.keys()) == {
        "bin_centers",
        "bin_accuracies",
        "bin_confidences",
        "bin_counts",
    }
    for key in bins_perf:
        assert len(bins_perf[key]) == 15
    assert sum(bins_perf["bin_counts"]) == pytest.approx(40.0, abs=1e-9)

    # Miscalibrated: constant prob 0.95 on 50% positives -> ECE == 0.45
    y_true_bad = np.array([0, 1] * 50, dtype=int)
    y_prob_bad = np.full(100, 0.95, dtype=float)
    ece_bad, _ = expected_calibration_error(y_true_bad, y_prob_bad, n_bins=15)
    assert ece_bad == pytest.approx(0.45, abs=1e-9)


def test_evaluate_binary_severity_and_regime() -> None:
    y_true_bin = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=int)
    y_prob_bin = np.array([0.05, 0.10, 0.15, 0.25, 0.65, 0.70, 0.80, 0.85, 0.90, 0.95])
    y_true_sev = np.array([-1, -1, -1, -1, 0, 0, 1, 1, 2, 2], dtype=int)
    y_prob_sev = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.8, 0.1, 0.1],
            [0.8, 0.1, 0.1],
            [0.8, 0.1, 0.1],
            [0.9, 0.05, 0.05],  # true 0, pred 0
            [0.2, 0.7, 0.1],  # true 0, pred 1
            [0.1, 0.8, 0.1],  # true 1, pred 1
            [0.1, 0.8, 0.1],  # true 1, pred 1
            [0.1, 0.1, 0.8],  # true 2, pred 2
            [0.1, 0.6, 0.3],  # true 2, pred 1
        ],
        dtype=float,
    )

    bin_metrics = evaluate_binary_ddi(y_true_bin, y_prob_bin)
    assert bin_metrics["auroc"] == pytest.approx(1.0, abs=1e-9)
    assert bin_metrics["auprc"] == pytest.approx(1.0, abs=1e-9)
    assert bin_metrics["recall_at_5_fpr"] == pytest.approx(1.0, abs=1e-9)
    assert bin_metrics["recall_at_10_fpr"] == pytest.approx(1.0, abs=1e-9)
    assert 0.0 <= bin_metrics["ece"] <= 1.0
    assert 0.0 <= bin_metrics["brier_score"] <= 1.0
    assert bin_metrics["n_samples"] == 10
    assert bin_metrics["n_positives"] == 6

    sev_metrics = evaluate_severity(y_true_sev, y_prob_sev)
    assert sev_metrics["n_positives"] == 6
    assert sev_metrics["major_recall"] == pytest.approx(0.5, abs=1e-9)
    assert len(sev_metrics["confusion_matrix"]) == 3
    assert sum(sum(row) for row in sev_metrics["confusion_matrix"]) == 6
    assert set(sev_metrics["per_class_f1"].keys()) == {"Minor", "Moderate", "Major"}

    regime_full = evaluate_regime(
        y_true_bin,
        y_prob_bin,
        y_true_sev=y_true_sev,
        y_prob_sev=y_prob_sev,
        regime_name="S2",
    )
    assert regime_full["regime_name"] == "S2"
    assert regime_full["auroc"] == pytest.approx(1.0, abs=1e-9)
    assert regime_full["severity"] is not None
    assert regime_full["severity"]["major_recall"] == pytest.approx(0.5, abs=1e-9)

    regime_bin_only = evaluate_regime(y_true_bin, y_prob_bin, regime_name="S1")
    assert regime_bin_only["regime_name"] == "S1"
    assert regime_bin_only["severity"] is None


def test_extract_error_cases_prioritizes_major_fn_and_high_conf_fp() -> None:
    pairs_df = pd.DataFrame(
        {
            "drug_a": ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"],
            "drug_b": ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"],
            "label": [0, 0, 0, 1, 1, 1, 1, 1],
            "severity_idx": [-1, -1, -1, 0, 1, 2, 2, 2],
        }
    )
    y_prob = np.array([0.92, 0.71, 0.20, 0.05, 0.10, 0.35, 0.12, 0.88], dtype=float)

    errors = extract_error_cases(pairs_df, y_prob, top_k_fp=2, top_k_fn=3, threshold=0.5)
    fps = errors["false_positives"]
    fns = errors["false_negatives"]

    assert [row["drug_a"] for row in fps] == ["A1", "A2"]
    assert all(row["label"] == 0 and row["predicted_prob"] >= 0.5 for row in fps)

    # FNs below 0.5 are: A4 (Minor, 0.05), A5 (Moderate, 0.10), A6 (Major, 0.35), A7 (Major, 0.12)
    # Must prioritize Major first (A7 before A6), then Moderate (A5)
    assert [row["drug_a"] for row in fns] == ["A7", "A6", "A5"]
    assert all(row["label"] == 1 and row["predicted_prob"] < 0.5 for row in fns)


# ---------------------------------------------------------------------------
# Calibrator tests
# ---------------------------------------------------------------------------


def test_platt_and_temperature_calibrators_nll_and_roundtrip() -> None:
    rng = np.random.default_rng(SEED)
    true_logits = rng.normal(0.0, 1.5, size=500)
    y_val = (rng.uniform(size=500) < expit(true_logits)).astype(int)
    # Overconfident & shifted uncalibrated logits
    overconfident_probs = expit(3.0 * true_logits + 0.8)
    raw_nll = _binary_nll(y_val, overconfident_probs)

    platt = PlattCalibrator().fit(overconfident_probs, y_val)
    platt_probs = platt.transform(overconfident_probs)
    assert np.all((platt_probs >= 0.0) & (platt_probs <= 1.0))
    assert _binary_nll(y_val, platt_probs) < raw_nll

    platt_reloaded = PlattCalibrator.from_dict(platt.to_dict())
    np.testing.assert_allclose(
        platt_reloaded.transform(overconfident_probs),
        platt_probs,
        atol=1e-12,
    )

    # Purely overconfident (zero bias) for temperature scaling
    sharp_probs = expit(3.0 * true_logits)
    sharp_nll = _binary_nll(y_val, sharp_probs)

    temp = TemperatureCalibrator().fit(sharp_probs, y_val)
    temp_probs = temp.transform(sharp_probs)
    assert temp.temperature_ > 1.0
    assert np.all((temp_probs >= 0.0) & (temp_probs <= 1.0))
    assert _binary_nll(y_val, temp_probs) <= sharp_nll

    temp_reloaded = TemperatureCalibrator.from_dict(temp.to_dict())
    np.testing.assert_allclose(
        temp_reloaded.transform(sharp_probs),
        temp_probs,
        atol=1e-12,
    )

    # Already well-calibrated probabilities must not worsen validation NLL
    well_cal_probs = expit(true_logits)
    base_nll = _binary_nll(y_val, well_cal_probs)
    assert _binary_nll(y_val, PlattCalibrator().fit(well_cal_probs, y_val).transform(well_cal_probs)) <= base_nll + 1e-6
    assert (
        _binary_nll(
            y_val,
            TemperatureCalibrator().fit(well_cal_probs, y_val).transform(well_cal_probs),
        )
        <= base_nll + 1e-9
    )


# ---------------------------------------------------------------------------
# DrugDegreeBaseline tests
# ---------------------------------------------------------------------------


def test_drug_degree_baseline_order_invariance_hub_bias_and_s2_constant(tmp_path: Path) -> None:
    train_degrees = {
        "HubA": 80,
        "HubB": 75,
        "HubC": 70,
        "MidA": 25,
        "MidB": 20,
        "LowA": 2,
        "LowB": 1,
        "LowC": 1,
    }
    rows = []
    labels = []
    sevs = []
    # High-degree pairs are mostly positive; low-degree pairs are mostly negative
    pos_pairs = [
        ("HubA", "HubB", 2),
        ("HubA", "HubC", 2),
        ("HubB", "HubC", 1),
        ("HubA", "MidA", 1),
        ("HubB", "MidB", 0),
        ("HubC", "MidA", 2),
    ] * 8
    neg_pairs = [
        ("LowA", "LowB", -1),
        ("LowA", "LowC", -1),
        ("LowB", "LowC", -1),
        ("MidA", "LowA", -1),
        ("MidB", "LowB", -1),
        ("MidA", "LowC", -1),
    ] * 8
    for a, b, s in pos_pairs:
        rows.append((a, b))
        labels.append(1)
        sevs.append(s)
    for a, b, s in neg_pairs:
        rows.append((a, b))
        labels.append(0)
        sevs.append(s)

    pairs_train = pd.DataFrame(rows, columns=["drug_a", "drug_b"])
    y_bin_train = np.array(labels, dtype=np.int64)
    y_sev_train = np.array(sevs, dtype=np.int64)

    baseline = DrugDegreeBaseline(seed=SEED).fit(
        pairs_train,
        y_bin_train,
        y_sev_train,
        train_degrees=train_degrees,
    )

    # Order invariance: (A, B) == (B, A)
    p_ab = pd.DataFrame([("HubA", "LowB"), ("MidA", "HubC")], columns=["drug_a", "drug_b"])
    p_ba = pd.DataFrame([("LowB", "HubA"), ("HubC", "MidA")], columns=["drug_a", "drug_b"])
    prob_ab, sev_ab, risk_ab = baseline.predict_risk(p_ab)
    prob_ba, sev_ba, risk_ba = baseline.predict_risk(p_ba)
    np.testing.assert_allclose(prob_ab, prob_ba, atol=1e-6)
    np.testing.assert_allclose(sev_ab, sev_ba, atol=1e-6)
    np.testing.assert_allclose(risk_ab, risk_ba, atol=1e-6)

    # Hub S0 pair scores strictly higher than low-degree S0 pair
    s0_check = pd.DataFrame([("HubA", "HubB"), ("LowA", "LowB")], columns=["drug_a", "drug_b"])
    s0_probs = baseline.predict_proba(s0_check)
    assert s0_probs[0] > s0_probs[1]

    # Unseen S2 drugs receive constant baseline probability (proving popularity bias)
    s2_pairs = pd.DataFrame(
        [("Unseen1", "Unseen2"), ("Unseen3", "Unseen4"), ("Unseen5", "Unseen6")],
        columns=["drug_a", "drug_b"],
    )
    s2_probs = baseline.predict_proba(s2_pairs)
    np.testing.assert_allclose(s2_probs, np.full_like(s2_probs, s2_probs[0]), atol=1e-12)
    assert s0_probs[0] > s2_probs[0]

    # Severity rows sum to 1 and match positive class priors
    s2_sev = baseline.predict_severity_proba(s2_pairs)
    assert s2_sev.shape == (3, 3)
    np.testing.assert_allclose(s2_sev.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(s2_sev[0], [1 / 6, 2 / 6, 3 / 6], atol=1e-6)

    # Calibration and save/load round-trip
    baseline.fit_calibrator(pairs_train, y_bin_train, method="platt")
    cal_probs = baseline.predict_proba(s0_check)
    save_path = tmp_path / "degree_baseline.joblib"
    baseline.save(save_path)
    reloaded = DrugDegreeBaseline.load(save_path)
    np.testing.assert_allclose(reloaded.predict_proba(s0_check), cal_probs, atol=1e-9)


# ---------------------------------------------------------------------------
# Structural classical models (LR, RF, XGBoost) tests
# ---------------------------------------------------------------------------


def _build_model(model_name: str) -> LogisticRegressionDDI | RandomForestDDI | XGBoostDDI:
    if model_name == "lr":
        return LogisticRegressionDDI(max_iter=500, seed=SEED)
    if model_name == "rf":
        return RandomForestDDI(n_estimators=25, max_depth=6, n_jobs=1, seed=SEED)
    if model_name == "xgb":
        return XGBoostDDI(n_estimators=25, max_depth=4, learning_rate=0.1, use_gpu=False, n_jobs=1, seed=SEED)
    raise ValueError(model_name)


@pytest.mark.parametrize("model_name", ["lr", "rf", "xgb"])
def test_structural_classical_models_fit_predict_order_invariance_and_determinism(
    model_name: str,
) -> None:
    data = _make_symmetric_pair_dataset()
    model = _build_model(model_name)
    model.fit(data["X_train"], data["y_bin_train"], data["y_sev_train"])

    ddi_prob, sev_probs, risk_index = model.predict_risk(data["X_test"])
    n_test = len(data["X_test"])

    assert ddi_prob.shape == (n_test,)
    assert sev_probs.shape == (n_test, 3)
    assert risk_index.shape == (n_test,)
    assert np.all((ddi_prob >= 0.0) & (ddi_prob <= 1.0))
    assert np.all((sev_probs >= 0.0) & (sev_probs <= 1.0))
    np.testing.assert_allclose(sev_probs.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(risk_index, compute_risk_index(ddi_prob, sev_probs), atol=1e-6)

    # Order invariance: swapped symmetric features yield identical predictions
    ddi_swapped, sev_swapped, risk_swapped = model.predict_risk(data["X_test_swapped"])
    np.testing.assert_allclose(ddi_prob, ddi_swapped, atol=1e-6)
    np.testing.assert_allclose(sev_probs, sev_swapped, atol=1e-6)
    np.testing.assert_allclose(risk_index, risk_swapped, atol=1e-6)

    # Deterministic reproducibility with seed=42
    model_repeat = _build_model(model_name)
    model_repeat.fit(data["X_train"], data["y_bin_train"], data["y_sev_train"])
    np.testing.assert_allclose(model_repeat.predict_proba(data["X_test"]), ddi_prob, atol=1e-6)
    np.testing.assert_allclose(
        model_repeat.predict_severity_proba(data["X_test"]),
        sev_probs,
        atol=1e-6,
    )


@pytest.mark.parametrize("model_name", ["lr", "rf", "xgb"])
@pytest.mark.parametrize("cal_method", ["platt", "temperature"])
def test_structural_models_calibration_and_save_load_roundtrip(
    model_name: str,
    cal_method: str,
    tmp_path: Path,
) -> None:
    data = _make_symmetric_pair_dataset()
    model = _build_model(model_name)
    model.fit(data["X_train"], data["y_bin_train"], data["y_sev_train"])

    raw_val_probs = model.predict_proba(data["X_val"])
    raw_val_nll = _binary_nll(data["y_bin_val"], raw_val_probs)

    # Fit calibrator passing feature matrix X_val directly
    model.fit_calibrator(data["X_val"], data["y_bin_val"], method=cal_method)
    cal_val_probs = model.predict_proba(data["X_val"])
    assert np.all((cal_val_probs >= 0.0) & (cal_val_probs <= 1.0))
    assert _binary_nll(data["y_bin_val"], cal_val_probs) <= raw_val_nll + 1e-6

    # Also verify passing precomputed 1D val_probs produces identical calibration
    model_from_probs = _build_model(model_name)
    model_from_probs.fit(data["X_train"], data["y_bin_train"], data["y_sev_train"])
    model_from_probs.fit_calibrator(raw_val_probs, data["y_bin_val"], method=cal_method)
    np.testing.assert_allclose(
        model_from_probs.predict_proba(data["X_test"]),
        model.predict_proba(data["X_test"]),
        atol=1e-6,
    )

    # Save / load round-trip preserves calibrated binary, severity, and risk predictions
    expected_ddi, expected_sev, expected_risk = model.predict_risk(data["X_test"])
    artifact_path = tmp_path / f"{model_name}_{cal_method}.joblib"
    model.save(artifact_path)
    reloaded = type(model).load(artifact_path)
    got_ddi, got_sev, got_risk = reloaded.predict_risk(data["X_test"])

    np.testing.assert_allclose(got_ddi, expected_ddi, atol=1e-6)
    np.testing.assert_allclose(got_sev, expected_sev, atol=1e-6)
    np.testing.assert_allclose(got_risk, expected_risk, atol=1e-6)


def test_xgboost_early_stopping_and_shap_tree_explainer() -> None:
    data = _make_symmetric_pair_dataset()
    model = XGBoostDDI(
        n_estimators=40,
        max_depth=4,
        learning_rate=0.1,
        use_gpu=False,
        early_stopping_rounds=5,
        n_jobs=1,
        seed=SEED,
    )
    model.fit(
        data["X_train"],
        data["y_bin_train"],
        data["y_sev_train"],
        X_val=data["X_val"],
        y_bin_val=data["y_bin_val"],
    )

    assert model.binary_model is not None
    assert model.severity_model is not None

    explainer = shap.TreeExplainer(model.binary_model)
    shap_values = explainer.shap_values(data["X_test"][:5])
    assert shap_values.shape == (5, data["X_test"].shape[1])
    assert np.all(np.isfinite(shap_values))


@pytest.mark.parametrize("model_name", ["lr", "rf", "xgb"])
def test_severity_prediction_handles_missing_class_subset(model_name: str) -> None:
    data = _make_symmetric_pair_dataset()
    y_sev_partial = data["y_sev_train"].copy()
    # Replace all Moderate (1) labels with Major (2) so class 1 is absent during fit
    y_sev_partial[y_sev_partial == 1] = 2

    model = _build_model(model_name)
    model.fit(data["X_train"], data["y_bin_train"], y_sev_partial)

    sev_probs = model.predict_severity_proba(data["X_test"])
    assert sev_probs.shape == (len(data["X_test"]), 3)
    np.testing.assert_allclose(sev_probs.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(sev_probs[:, 1], 0.0, atol=1e-9)


@pytest.mark.parametrize("method", ["platt", "temperature"])
def test_regime_calibrator_routing_and_json_roundtrip(method: str) -> None:
    rng = np.random.default_rng(SEED)
    warm_logits = rng.normal(0.0, 1.5, size=300)
    warm_y = (rng.uniform(size=300) < expit(warm_logits)).astype(int)
    warm_probs = expit(1.5 * warm_logits + 0.4)

    cold_logits = rng.normal(0.0, 1.5, size=300)
    cold_y = (rng.uniform(size=300) < expit(cold_logits)).astype(int)
    cold_probs = expit(4.0 * cold_logits - 0.9)

    reg_cal = RegimeCalibrator().fit(warm_probs, warm_y, cold_probs, cold_y, method=method)

    probe = np.array([0.1, 0.3, 0.5, 0.7, 0.9], dtype=np.float64)
    out_s0 = reg_cal.transform(probe, regime="S0")
    out_warm = reg_cal.transform(probe, regime="warm")
    out_s1 = reg_cal.transform(probe, regime="S1")
    out_s2 = reg_cal.transform(probe, regime="S2")
    out_cold = reg_cal.transform(probe, regime="cold")

    np.testing.assert_allclose(out_s0, out_warm, atol=1e-12)
    np.testing.assert_allclose(out_s1, out_s2, atol=1e-12)
    np.testing.assert_allclose(out_s1, out_cold, atol=1e-12)
    assert not np.allclose(out_s0, out_s1)

    payload = json.loads(json.dumps(reg_cal.to_dict()))
    restored = RegimeCalibrator.from_dict(payload)
    np.testing.assert_allclose(restored.transform(probe, regime="S0"), out_s0, atol=1e-12)
    np.testing.assert_allclose(restored.transform(probe, regime="S1"), out_s1, atol=1e-12)

    with pytest.raises(ValueError, match="Unsupported regime"):
        reg_cal.transform(probe, regime="S99")


def test_classical_model_fit_regime_calibrator_and_save_load(tmp_path: Path) -> None:
    data = _make_symmetric_pair_dataset()
    model = XGBoostDDI(n_estimators=20, max_depth=4, learning_rate=0.1, use_gpu=False, n_jobs=1, seed=SEED)
    model.fit(data["X_train"], data["y_bin_train"], data["y_sev_train"])

    raw_val = model.predict_proba(data["X_val"])
    # Create distinct cold validation distribution so warm vs cold calibrators differ
    cold_probs = np.clip(raw_val * 0.7 + 0.15, 1e-4, 1.0 - 1e-4)
    cold_labels = data["y_bin_val"]

    model.fit_regime_calibrator(data["X_val"], data["y_bin_val"], cold_probs, cold_labels, method="platt")

    p_default = model.predict_proba(data["X_test"])
    p_s1 = model.predict_proba(data["X_test"], regime="S1")
    p_s0 = model.predict_proba(data["X_test"], regime="S0")
    np.testing.assert_allclose(p_default, p_s1, atol=1e-12)
    assert not np.allclose(p_s0, p_s1)

    save_path = tmp_path / "xgb_regime_cal.joblib"
    model.save(save_path)
    reloaded = XGBoostDDI.load(save_path)
    np.testing.assert_allclose(reloaded.predict_proba(data["X_test"], regime="S0"), p_s0, atol=1e-9)
    np.testing.assert_allclose(reloaded.predict_proba(data["X_test"], regime="S1"), p_s1, atol=1e-9)


@pytest.mark.parametrize("model_cls", [RandomForestDDI, XGBoostDDI])
def test_major_class_boost_increases_major_probability(model_cls: type[RandomForestDDI] | type[XGBoostDDI]) -> None:
    data = _make_symmetric_pair_dataset()

    with pytest.raises(ValueError, match="major_class_boost"):
        model_cls(major_class_boost=0.0)

    kwargs: dict[str, Any] = {"n_estimators": 25, "max_depth": 4, "n_jobs": 1, "seed": SEED}
    if model_cls is XGBoostDDI:
        kwargs["use_gpu"] = False
        kwargs["learning_rate"] = 0.1

    m_base = model_cls(major_class_boost=1.0, **kwargs).fit(
        data["X_train"], data["y_bin_train"], data["y_sev_train"]
    )
    m_boosted = model_cls(major_class_boost=5.0, **kwargs).fit(
        data["X_train"], data["y_bin_train"], data["y_sev_train"]
    )

    assert m_base.major_class_boost == 1.0
    assert m_boosted.major_class_boost == 5.0

    probs_base = m_base.predict_severity_proba(data["X_test"])
    probs_boosted = m_boosted.predict_severity_proba(data["X_test"])
    assert float(probs_boosted[:, 2].mean()) > float(probs_base[:, 2].mean())
