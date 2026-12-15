"""Evaluation metrics, severity-aware Risk Index, calibration, and error-case extraction."""

from __future__ import annotations

import inspect
from typing import Any, overload

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)

from src import SEED, SEVERITY_LABELS, SEVERITY_WEIGHTS

_SEVERITY_WEIGHT_VECTOR = np.asarray(SEVERITY_WEIGHTS, dtype=np.float64)


def _make_logistic_regression(
    alpha: float = 1.0,
    **kwargs: Any,
) -> LogisticRegression:
    """Instantiate LogisticRegression cleanly across scikit-learn <1.10 (C) and >=1.10 (alpha)."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=alpha, **kwargs)
    c_val = float(1.0 / max(alpha, 1e-12))
    return LogisticRegression(C=c_val, **kwargs)


def _probs_to_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Convert probabilities into numerically safe log-odds."""
    clipped = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def _stable_bce_from_logits(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Compute numerically stable mean binary cross-entropy from logits."""
    return float(np.mean(np.logaddexp(0.0, logits) - y_true * logits))


@overload
def compute_risk_index(ddi_prob: float, severity_probs: np.ndarray) -> float: ...


@overload
def compute_risk_index(ddi_prob: np.ndarray, severity_probs: np.ndarray) -> np.ndarray: ...


def compute_risk_index(
    ddi_prob: np.ndarray | float,
    severity_probs: np.ndarray,
) -> np.ndarray | float:
    """Compute severity-aware Risk Index clipped to ``[0.0, 1.0]``.

    Formula: ``ddi_prob * (0.25 * P_minor + 0.60 * P_moderate + 1.00 * P_major)``.
    """
    sev = np.asarray(severity_probs, dtype=np.float64)
    is_scalar = np.ndim(ddi_prob) == 0

    if is_scalar:
        if sev.ndim != 1 or sev.shape[0] != 3:
            raise ValueError(
                f"Expected severity_probs of shape (3,) for scalar ddi_prob, got {sev.shape}."
            )
        expected_severity = float(np.dot(sev, _SEVERITY_WEIGHT_VECTOR))
        risk = float(ddi_prob) * expected_severity
        return float(np.clip(risk, 0.0, 1.0))

    prob_arr = np.asarray(ddi_prob, dtype=np.float64)
    if prob_arr.ndim != 1:
        raise ValueError(f"Expected 1D ddi_prob array, got shape {prob_arr.shape}.")
    if sev.ndim != 2 or sev.shape[1] != 3 or sev.shape[0] != prob_arr.shape[0]:
        raise ValueError(
            f"Mismatched shapes: ddi_prob {prob_arr.shape} vs severity_probs {sev.shape}."
        )
    expected_severity_vec = sev @ _SEVERITY_WEIGHT_VECTOR
    return np.clip(prob_arr * expected_severity_vec, 0.0, 1.0)


def recall_at_fpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_fpr: float,
) -> float:
    """Return maximum TPR achieved while ``FPR <= target_fpr``, or NaN for single-class inputs."""
    if not (0.0 <= target_fpr <= 1.0):
        raise ValueError(f"target_fpr must be in [0.0, 1.0], got {target_fpr}.")

    y_t = np.asarray(y_true, dtype=np.int64).ravel()
    y_s = np.asarray(y_score, dtype=np.float64).ravel()
    if y_t.shape[0] != y_s.shape[0]:
        raise ValueError(f"Length mismatch: y_true ({y_t.shape[0]}) vs y_score ({y_s.shape[0]}).")
    if y_t.shape[0] == 0 or np.unique(y_t).size < 2:
        return float("nan")

    fpr, tpr, _ = roc_curve(y_t, y_s, drop_intermediate=False)
    valid = fpr <= (target_fpr + 1e-12)
    if not np.any(valid):
        return 0.0
    return float(np.max(tpr[valid]))


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> tuple[float, dict[str, list[float]]]:
    """Compute uniform-bin Expected Calibration Error (ECE) and reliability curve statistics."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")

    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    probs = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    if y_t.shape[0] != probs.shape[0]:
        raise ValueError(f"Length mismatch: y_true ({y_t.shape[0]}) vs y_prob ({probs.shape[0]}).")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = [float(0.5 * (edges[i] + edges[i + 1])) for i in range(n_bins)]
    bin_accuracies: list[float] = []
    bin_confidences: list[float] = []
    bin_counts: list[float] = []

    n_samples = y_t.shape[0]
    if n_samples == 0:
        zeros = [0.0] * n_bins
        return float("nan"), {
            "bin_centers": bin_centers,
            "bin_accuracies": zeros.copy(),
            "bin_confidences": zeros.copy(),
            "bin_counts": zeros.copy(),
        }

    bin_ids = np.minimum((probs * n_bins).astype(np.int64), n_bins - 1)
    ece = 0.0
    for idx in range(n_bins):
        mask = bin_ids == idx
        count = int(np.count_nonzero(mask))
        bin_counts.append(float(count))
        if count > 0:
            acc = float(np.mean(y_t[mask]))
            conf = float(np.mean(probs[mask]))
            bin_accuracies.append(acc)
            bin_confidences.append(conf)
            ece += (count / n_samples) * abs(acc - conf)
        else:
            bin_accuracies.append(0.0)
            bin_confidences.append(0.0)

    return float(ece), {
        "bin_centers": bin_centers,
        "bin_accuracies": bin_accuracies,
        "bin_confidences": bin_confidences,
        "bin_counts": bin_counts,
    }


def evaluate_binary_ddi(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute binary DDI discrimination and calibration metrics."""
    y_t = np.asarray(y_true, dtype=np.int64).ravel()
    probs = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    if y_t.shape[0] != probs.shape[0]:
        raise ValueError(f"Length mismatch: y_true ({y_t.shape[0]}) vs y_prob ({probs.shape[0]}).")

    n_samples = int(y_t.shape[0])
    n_positives = int(np.sum(y_t == 1))
    has_both_classes = n_samples > 0 and np.unique(y_t).size >= 2

    auprc = float(average_precision_score(y_t, probs)) if has_both_classes else float("nan")
    auroc = float(roc_auc_score(y_t, probs)) if has_both_classes else float("nan")
    rec_5 = recall_at_fpr(y_t, probs, 0.05)
    rec_10 = recall_at_fpr(y_t, probs, 0.10)
    ece, reliability_bins = expected_calibration_error(y_t, probs, n_bins=n_bins)
    brier = float(brier_score_loss(y_t, probs)) if n_samples > 0 else float("nan")

    return {
        "auprc": auprc,
        "auroc": auroc,
        "recall_at_5_fpr": rec_5,
        "recall_at_10_fpr": rec_10,
        "ece": ece,
        "brier_score": brier,
        "reliability_bins": reliability_bins,
        "n_samples": n_samples,
        "n_positives": n_positives,
    }


def evaluate_severity(
    y_true_sev: np.ndarray,
    y_pred_sev_probs: np.ndarray,
) -> dict[str, Any]:
    """Evaluate 3-class clinical severity predictions strictly on positive pairs (``y_true_sev >= 0``)."""
    y_t = np.asarray(y_true_sev, dtype=np.int64).ravel()
    probs = np.asarray(y_pred_sev_probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != 3 or probs.shape[0] != y_t.shape[0]:
        raise ValueError(
            f"Expected y_pred_sev_probs of shape ({y_t.shape[0]}, 3), got {probs.shape}."
        )

    pos_mask = y_t >= 0
    n_positives = int(np.count_nonzero(pos_mask))
    if n_positives == 0:
        return {
            "macro_f1": float("nan"),
            "major_recall": float("nan"),
            "per_class_f1": {label: float("nan") for label in SEVERITY_LABELS},
            "confusion_matrix": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
            "n_positives": 0,
        }

    y_pos = y_t[pos_mask]
    y_pred = np.argmax(probs[pos_mask], axis=1).astype(np.int64)
    labels = [0, 1, 2]

    per_class = f1_score(y_pos, y_pred, labels=labels, average=None, zero_division=0.0)
    macro_f1 = float(f1_score(y_pos, y_pred, labels=labels, average="macro", zero_division=0.0))
    cm = confusion_matrix(y_pos, y_pred, labels=labels)
    major_total = int(cm[2].sum())
    major_recall = float(cm[2, 2] / major_total) if major_total > 0 else float("nan")

    return {
        "macro_f1": macro_f1,
        "major_recall": major_recall,
        "per_class_f1": {
            label: float(score) for label, score in zip(SEVERITY_LABELS, per_class)
        },
        "confusion_matrix": cm.tolist(),
        "n_positives": n_positives,
    }


def evaluate_regime(
    y_true_bin: np.ndarray,
    y_prob_bin: np.ndarray,
    y_true_sev: np.ndarray | None = None,
    y_prob_sev: np.ndarray | None = None,
    regime_name: str = "S0",
) -> dict[str, Any]:
    """Combine binary DDI evaluation and optional severity evaluation for an S0/S1/S2 regime."""
    result: dict[str, Any] = {"regime_name": regime_name}
    result.update(evaluate_binary_ddi(y_true_bin, y_prob_bin))
    if y_true_sev is not None and y_prob_sev is not None:
        result["severity"] = evaluate_severity(y_true_sev, y_prob_sev)
    else:
        result["severity"] = None
    return result


class PlattCalibrator:
    """Validation-only 1D logistic calibration over clipped log-odds."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps: float = float(eps)
        self.coef_: float = 1.0
        self.intercept_: float = 0.0
        self.is_fitted_: bool = False

    def fit(self, val_probs: np.ndarray, val_labels: np.ndarray) -> PlattCalibrator:
        """Fit 1D Platt scaling parameters strictly on validation probabilities and labels."""
        y_val = np.asarray(val_labels, dtype=np.int64).ravel()
        logits = _probs_to_logits(val_probs, eps=self.eps).reshape(-1, 1)
        if logits.shape[0] != y_val.shape[0]:
            raise ValueError("val_probs and val_labels must have identical lengths.")
        if np.unique(y_val).size < 2:
            raise ValueError("PlattCalibrator requires both positive and negative validation labels.")

        lr = _make_logistic_regression(
            alpha=1e-6,
            solver="lbfgs",
            max_iter=1000,
            random_state=SEED,
        )
        lr.fit(logits, y_val)
        self.coef_ = float(lr.coef_[0, 0])
        self.intercept_ = float(lr.intercept_[0])
        self.is_fitted_ = True
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        """Apply fitted Platt scaling to map raw probabilities into calibrated probabilities."""
        if not self.is_fitted_:
            raise RuntimeError("PlattCalibrator must be fitted before calling transform().")
        logits = _probs_to_logits(probs, eps=self.eps)
        calibrated = expit(self.coef_ * logits + self.intercept_)
        return np.clip(np.asarray(calibrated, dtype=np.float64), 0.0, 1.0)

    def to_dict(self) -> dict[str, Any]:
        """Serialize fitted calibrator parameters to a JSON-compatible dictionary."""
        if not self.is_fitted_:
            raise RuntimeError("Cannot serialize an unfitted PlattCalibrator.")
        return {
            "method": "platt",
            "coef": float(self.coef_),
            "intercept": float(self.intercept_),
            "eps": float(self.eps),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlattCalibrator:
        """Restore a fitted ``PlattCalibrator`` from a serialized dictionary."""
        obj = cls(eps=float(data.get("eps", 1e-6)))
        obj.coef_ = float(data["coef"])
        obj.intercept_ = float(data["intercept"])
        obj.is_fitted_ = True
        return obj


class TemperatureCalibrator:
    """Validation-only scalar temperature scaling minimizing binary NLL on logits."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps: float = float(eps)
        self.temperature_: float = 1.0
        self.is_fitted_: bool = False

    def fit(self, val_probs: np.ndarray, val_labels: np.ndarray) -> TemperatureCalibrator:
        """Optimize scalar temperature ``T > 0`` minimizing validation NLL."""
        y_val = np.asarray(val_labels, dtype=np.float64).ravel()
        logits = _probs_to_logits(val_probs, eps=self.eps).ravel()
        if logits.shape[0] != y_val.shape[0]:
            raise ValueError("val_probs and val_labels must have identical lengths.")
        if logits.shape[0] == 0:
            raise ValueError("TemperatureCalibrator requires non-empty validation data.")

        def _nll(temp: float) -> float:
            return _stable_bce_from_logits(logits / temp, y_val)

        opt = minimize_scalar(_nll, bounds=(0.05, 50.0), method="bounded")
        candidate_t = float(opt.x)
        if _nll(candidate_t) <= _nll(1.0):
            self.temperature_ = candidate_t
        else:
            self.temperature_ = 1.0
        self.is_fitted_ = True
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        """Apply temperature scaling ``sigmoid(logit(p) / T)``."""
        if not self.is_fitted_:
            raise RuntimeError("TemperatureCalibrator must be fitted before calling transform().")
        logits = _probs_to_logits(probs, eps=self.eps)
        calibrated = expit(logits / self.temperature_)
        return np.clip(np.asarray(calibrated, dtype=np.float64), 0.0, 1.0)

    def to_dict(self) -> dict[str, Any]:
        """Serialize fitted temperature parameter to a JSON-compatible dictionary."""
        if not self.is_fitted_:
            raise RuntimeError("Cannot serialize an unfitted TemperatureCalibrator.")
        return {
            "method": "temperature",
            "temperature": float(self.temperature_),
            "eps": float(self.eps),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TemperatureCalibrator:
        """Restore a fitted ``TemperatureCalibrator`` from a serialized dictionary."""
        obj = cls(eps=float(data.get("eps", 1e-6)))
        obj.temperature_ = float(data["temperature"])
        if obj.temperature_ <= 0.0:
            raise ValueError(f"Temperature must be > 0, got {obj.temperature_}.")
        obj.is_fitted_ = True
        return obj


class RegimeCalibrator:
    """Regime-aware calibrator routing warm (S0) and cold (S1/S2) probabilities separately."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps: float = float(eps)
        self.method: str = "platt"
        self.warm_calibrator: PlattCalibrator | TemperatureCalibrator | None = None
        self.cold_calibrator: PlattCalibrator | TemperatureCalibrator | None = None
        self.is_fitted_: bool = False

    def _make_calibrator(self, method: str) -> PlattCalibrator | TemperatureCalibrator:
        if method == "platt":
            return PlattCalibrator(eps=self.eps)
        if method == "temperature":
            return TemperatureCalibrator(eps=self.eps)
        raise ValueError(f"Unsupported calibration method: {method!r}")

    def fit(
        self,
        warm_val_probs: np.ndarray,
        warm_val_labels: np.ndarray,
        cold_val_probs: np.ndarray,
        cold_val_labels: np.ndarray,
        method: str = "platt",
    ) -> RegimeCalibrator:
        """Fit separate warm (S0) and cold (S1/S2) post-hoc calibrators on validation splits."""
        warm_cal = self._make_calibrator(method).fit(warm_val_probs, warm_val_labels)
        cold_cal = self._make_calibrator(method).fit(cold_val_probs, cold_val_labels)
        self.method = method
        self.warm_calibrator = warm_cal
        self.cold_calibrator = cold_cal
        self.is_fitted_ = True
        return self

    def transform(self, probs: np.ndarray, regime: str = "S1") -> np.ndarray:
        """Apply warm calibrator for S0/warm and cold calibrator for S1/S2/cold."""
        if not self.is_fitted_ or self.warm_calibrator is None or self.cold_calibrator is None:
            raise RuntimeError("RegimeCalibrator must be fitted before calling transform().")
        regime_key = regime.strip().lower()
        if regime_key in {"s0", "warm"}:
            return self.warm_calibrator.transform(probs)
        if regime_key in {"s1", "s2", "cold"}:
            return self.cold_calibrator.transform(probs)
        raise ValueError(f"Unsupported regime: {regime!r}. Expected S0/warm or S1/S2/cold.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize fitted warm and cold calibrators to a JSON-compatible dictionary."""
        if not self.is_fitted_ or self.warm_calibrator is None or self.cold_calibrator is None:
            raise RuntimeError("Cannot serialize an unfitted RegimeCalibrator.")
        return {
            "type": "regime",
            "method": self.method,
            "eps": float(self.eps),
            "warm": self.warm_calibrator.to_dict(),
            "cold": self.cold_calibrator.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RegimeCalibrator:
        """Restore a fitted ``RegimeCalibrator`` from a serialized dictionary."""
        obj = cls(eps=float(data.get("eps", 1e-6)))
        obj.method = str(data.get("method", "platt"))

        def _restore(sub: dict[str, Any]) -> PlattCalibrator | TemperatureCalibrator:
            sub_method = str(sub.get("method", obj.method))
            if sub_method == "platt":
                return PlattCalibrator.from_dict(sub)
            if sub_method == "temperature":
                return TemperatureCalibrator.from_dict(sub)
            raise ValueError(f"Unsupported calibration method in dict: {sub_method!r}")

        obj.warm_calibrator = _restore(data["warm"])
        obj.cold_calibrator = _restore(data["cold"])
        obj.is_fitted_ = True
        return obj


def _to_python_scalar(value: Any) -> Any:
    """Convert NumPy/Pandas scalar values into plain JSON-friendly Python primitives."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def extract_error_cases(
    pairs_df: pd.DataFrame,
    y_prob: np.ndarray,
    top_k_fp: int = 5,
    top_k_fn: int = 5,
    threshold: float = 0.5,
) -> dict[str, list[dict[str, Any]]]:
    """Extract highest-confidence False Positives and Major-prioritized False Negatives."""
    if "label" not in pairs_df.columns:
        raise ValueError("pairs_df must contain a 'label' column.")
    probs = np.asarray(y_prob, dtype=np.float64).ravel()
    if len(pairs_df) != probs.shape[0]:
        raise ValueError(
            f"Length mismatch: pairs_df ({len(pairs_df)}) vs y_prob ({probs.shape[0]})."
        )

    df = pairs_df.reset_index(drop=True).copy()
    df["predicted_prob"] = probs
    has_drug_cols = "drug_a" in df.columns and "drug_b" in df.columns
    has_sev = "severity_idx" in df.columns

    # False Positives: true label == 0, predicted_prob >= threshold, highest prob first
    fp_df = df[(df["label"] == 0) & (df["predicted_prob"] >= threshold)].copy()
    fp_sort_cols = ["predicted_prob"] + (["drug_a", "drug_b"] if has_drug_cols else [])
    fp_sort_asc = [False] + ([True, True] if has_drug_cols else [])
    fp_df = fp_df.sort_values(by=fp_sort_cols, ascending=fp_sort_asc, kind="mergesort").head(
        max(0, top_k_fp)
    )

    # False Negatives: true label == 1, predicted_prob < threshold, Major severity first then lowest prob
    fn_df = df[(df["label"] == 1) & (df["predicted_prob"] < threshold)].copy()
    fn_sort_cols: list[str] = []
    fn_sort_asc: list[bool] = []
    if has_sev:
        fn_sort_cols.append("severity_idx")
        fn_sort_asc.append(False)
    fn_sort_cols.append("predicted_prob")
    fn_sort_asc.append(True)
    if has_drug_cols:
        fn_sort_cols.extend(["drug_a", "drug_b"])
        fn_sort_asc.extend([True, True])
    fn_df = fn_df.sort_values(by=fn_sort_cols, ascending=fn_sort_asc, kind="mergesort").head(
        max(0, top_k_fn)
    )

    def _serialize_rows(frame: pd.DataFrame, error_type: str) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for row in frame.to_dict(orient="records"):
            cleaned = {str(k): _to_python_scalar(v) for k, v in row.items()}
            cleaned["error_type"] = error_type
            if has_sev and "severity_label" not in cleaned:
                sev_idx = int(cleaned["severity_idx"])
                cleaned["severity_label"] = (
                    SEVERITY_LABELS[sev_idx] if 0 <= sev_idx < len(SEVERITY_LABELS) else "None"
                )
            records.append(cleaned)
        return records

    return {
        "false_positives": _serialize_rows(fp_df, "FP"),
        "false_negatives": _serialize_rows(fn_df, "FN"),
    }
