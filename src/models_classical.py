"""Classical DDI model suite: DrugDegreeBaseline, LogisticRegressionDDI, RandomForestDDI, XGBoostDDI."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, TypeVar

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src import SEED
from src.evaluate import (
    PlattCalibrator,
    RegimeCalibrator,
    TemperatureCalibrator,
    _make_logistic_regression,
    compute_risk_index,
)

CalibratorMethod = Literal["platt", "temperature"]
ModelT = TypeVar("ModelT", bound="ClassicalDDIModel")
PairInput = pd.DataFrame | Sequence[tuple[str, str]]

_NUM_SEVERITY_CLASSES = 3


def _expand_severity_probs(
    raw_probs: np.ndarray,
    present_classes: np.ndarray,
) -> np.ndarray:
    """Map predicted class probabilities into a normalized ``(N, 3)`` severity array."""
    probs = np.asarray(raw_probs, dtype=np.float64)
    if probs.ndim == 1:
        probs = probs.reshape(-1, 1)
    n_samples = probs.shape[0]
    full = np.zeros((n_samples, _NUM_SEVERITY_CLASSES), dtype=np.float64)
    for col_idx, cls_id in enumerate(present_classes.tolist()):
        cls_int = int(cls_id)
        if 0 <= cls_int < _NUM_SEVERITY_CLASSES:
            full[:, cls_int] = probs[:, col_idx]
    full = np.clip(full, 0.0, 1.0)
    row_sums = full.sum(axis=1, keepdims=True)
    zero_rows = row_sums.ravel() <= 0.0
    if np.any(zero_rows):
        full[zero_rows] = 1.0 / _NUM_SEVERITY_CLASSES
        row_sums = full.sum(axis=1, keepdims=True)
    return full / row_sums


def _class_priors_from_severity(y_sev: np.ndarray) -> np.ndarray:
    """Compute 3-class empirical severity frequencies strictly from positive rows (``y_sev >= 0``)."""
    y_arr = np.asarray(y_sev, dtype=np.int64).ravel()
    pos = y_arr[(y_arr >= 0) & (y_arr < _NUM_SEVERITY_CLASSES)]
    if pos.size == 0:
        return np.full(_NUM_SEVERITY_CLASSES, 1.0 / _NUM_SEVERITY_CLASSES, dtype=np.float64)
    counts = np.bincount(pos, minlength=_NUM_SEVERITY_CLASSES).astype(np.float64)
    return counts / counts.sum()


def _positive_severity_subset(
    X: np.ndarray,
    y_sev: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract positive rows (``y_sev >= 0``) and their sorted unique severity classes."""
    y_arr = np.asarray(y_sev, dtype=np.int64).ravel()
    if X.shape[0] != y_arr.shape[0]:
        raise ValueError(f"Row count mismatch: X ({X.shape[0]}) vs y_sev ({y_arr.shape[0]}).")
    mask = y_arr >= 0
    X_pos = X[mask]
    y_pos = y_arr[mask]
    if np.any(y_pos >= _NUM_SEVERITY_CLASSES):
        raise ValueError("Severity labels must be in {-1, 0, 1, 2}.")
    classes = np.unique(y_pos)
    return X_pos, y_pos, classes


def _cuda_available() -> bool:
    """Check whether CUDA is usable in the local runtime without requiring PyTorch."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


class ClassicalDDIModel(ABC):
    """Shared interface for classical DDI models with calibration, severity, and Risk Index."""

    def __init__(self, seed: int = SEED) -> None:
        self.seed: int = int(seed)
        self.calibrator: PlattCalibrator | TemperatureCalibrator | None = None
        self.regime_calibrator: RegimeCalibrator | None = None
        self.binary_model: Any = None
        self.severity_model: Any = None
        self._severity_classes: np.ndarray = np.arange(_NUM_SEVERITY_CLASSES, dtype=np.int64)
        self._severity_fallback_priors: np.ndarray = np.full(
            _NUM_SEVERITY_CLASSES, 1.0 / _NUM_SEVERITY_CLASSES, dtype=np.float64
        )
        self.is_fitted_: bool = False

    def _require_fitted(self) -> None:
        if not self.is_fitted_:
            raise RuntimeError(f"{type(self).__name__} must be fitted before inference.")

    @abstractmethod
    def _predict_raw_proba(self, X: Any) -> np.ndarray:
        """Return uncalibrated binary DDI probabilities of shape ``(N,)`` in ``[0, 1]``."""

    def predict_proba(self, X: Any, regime: str | None = None) -> np.ndarray:
        """Return binary DDI probabilities in ``[0, 1]`` (calibrated if calibrator is fitted)."""
        self._require_fitted()
        raw_probs = np.clip(np.asarray(self._predict_raw_proba(X), dtype=np.float64), 0.0, 1.0)
        if self.regime_calibrator is not None:
            return self.regime_calibrator.transform(raw_probs, regime=regime or "S1")
        if self.calibrator is not None:
            return self.calibrator.transform(raw_probs)
        return raw_probs

    @abstractmethod
    def predict_severity_proba(self, X: Any) -> np.ndarray:
        """Return 3-class severity probabilities of shape ``(N, 3)`` summing to 1.0."""

    def predict_risk(
        self,
        X: Any,
        regime: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(ddi_prob, severity_probs, risk_index)`` for input batch ``X``."""
        ddi_prob = self.predict_proba(X, regime=regime)
        sev_probs = self.predict_severity_proba(X)
        risk_index = compute_risk_index(ddi_prob, sev_probs)
        return ddi_prob, sev_probs, np.asarray(risk_index, dtype=np.float64)

    def fit_calibrator(
        self,
        val_probs_or_X: Any,
        val_y_bin: np.ndarray,
        method: CalibratorMethod = "platt",
    ) -> PlattCalibrator | TemperatureCalibrator:
        """Fit a post-hoc probability calibrator strictly on validation data."""
        self._require_fitted()
        if isinstance(val_probs_or_X, np.ndarray) and val_probs_or_X.ndim == 1:
            raw_val_probs = np.asarray(val_probs_or_X, dtype=np.float64)
        else:
            raw_val_probs = self._predict_raw_proba(val_probs_or_X)

        if method == "platt":
            calibrator: PlattCalibrator | TemperatureCalibrator = PlattCalibrator().fit(
                raw_val_probs, val_y_bin
            )
        elif method == "temperature":
            calibrator = TemperatureCalibrator().fit(raw_val_probs, val_y_bin)
        else:
            raise ValueError(f"Unsupported calibration method: {method!r}")

        self.calibrator = calibrator
        return calibrator

    def fit_regime_calibrator(
        self,
        warm_val_probs_or_X: Any,
        warm_val_y_bin: np.ndarray,
        cold_val_probs_or_X: Any,
        cold_val_y_bin: np.ndarray,
        method: CalibratorMethod = "platt",
    ) -> RegimeCalibrator:
        """Fit a regime-aware (warm S0 vs. cold S1/S2) post-hoc calibrator on validation data."""
        self._require_fitted()

        def _resolve_raw(probs_or_X: Any) -> np.ndarray:
            if isinstance(probs_or_X, np.ndarray) and probs_or_X.ndim == 1:
                return np.asarray(probs_or_X, dtype=np.float64)
            return self._predict_raw_proba(probs_or_X)

        warm_raw = _resolve_raw(warm_val_probs_or_X)
        cold_raw = _resolve_raw(cold_val_probs_or_X)
        reg_cal = RegimeCalibrator().fit(
            warm_raw,
            warm_val_y_bin,
            cold_raw,
            cold_val_y_bin,
            method=method,
        )
        self.regime_calibrator = reg_cal
        return reg_cal

    def save(self, path: Path) -> None:
        """Persist fitted model and optional calibrator to ``path`` using ``joblib``."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)

    @classmethod
    def load(cls: type[ModelT], path: Path) -> ModelT:
        """Load a persisted classical model artifact from ``path``."""
        loaded = joblib.load(Path(path))
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected {cls.__name__} artifact, got {type(loaded).__name__}.")
        return loaded


class DrugDegreeBaseline(ClassicalDDIModel):
    """Order-invariant degree-only popularity baseline exposing hub bias vs. S2 cold start."""

    def __init__(self, seed: int = SEED) -> None:
        super().__init__(seed=seed)
        self.train_degrees: dict[str, int] = {}

    @staticmethod
    def _extract_pair_iter(pairs: PairInput) -> list[tuple[str, str]]:
        if isinstance(pairs, pd.DataFrame):
            if "drug_a" not in pairs.columns or "drug_b" not in pairs.columns:
                raise ValueError("pairs DataFrame must contain 'drug_a' and 'drug_b' columns.")
            return [
                (str(a), str(b)) for a, b in zip(pairs["drug_a"].tolist(), pairs["drug_b"].tolist())
            ]
        return [(str(a), str(b)) for a, b in pairs]

    def featurize_pairs(self, pairs: PairInput) -> np.ndarray:
        """Compute symmetric degree features ``[deg(A)+deg(B), |deg(A)-deg(B)|, log1p(deg(A)*deg(B))]``."""
        pair_list = self._extract_pair_iter(pairs)
        n_pairs = len(pair_list)
        feats = np.zeros((n_pairs, 3), dtype=np.float64)
        for idx, (drug_a, drug_b) in enumerate(pair_list):
            deg_a = float(self.train_degrees.get(drug_a, 0))
            deg_b = float(self.train_degrees.get(drug_b, 0))
            feats[idx, 0] = deg_a + deg_b
            feats[idx, 1] = abs(deg_a - deg_b)
            feats[idx, 2] = np.log1p(deg_a * deg_b)
        return feats

    def fit(
        self,
        pairs_train: PairInput,
        y_bin_train: np.ndarray,
        y_sev_train: np.ndarray,
        train_degrees: dict[str, int],
        pairs_val: PairInput | None = None,
        y_bin_val: np.ndarray | None = None,
    ) -> DrugDegreeBaseline:
        """Fit degree-only L2 logistic regression and positive-class severity prior."""
        del pairs_val, y_bin_val  # Reserved for uniform interface; never leaked into training.
        self.train_degrees = {str(k): int(v) for k, v in train_degrees.items()}
        X_deg = self.featurize_pairs(pairs_train)
        y_bin = np.asarray(y_bin_train, dtype=np.int64).ravel()
        if X_deg.shape[0] != y_bin.shape[0]:
            raise ValueError("pairs_train and y_bin_train must have equal length.")

        self.binary_model = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    _make_logistic_regression(
                        alpha=1.0,
                        max_iter=500,
                        random_state=self.seed,
                    ),
                ),
            ]
        )
        self.binary_model.fit(X_deg, y_bin)
        self._severity_fallback_priors = _class_priors_from_severity(y_sev_train)
        self.severity_model = None
        self.calibrator = None
        self.regime_calibrator = None
        self.is_fitted_ = True
        return self

    def _predict_raw_proba(self, X: PairInput) -> np.ndarray:
        X_deg = self.featurize_pairs(X)
        return np.asarray(self.binary_model.predict_proba(X_deg)[:, 1], dtype=np.float64)

    def predict_severity_proba(self, X: PairInput) -> np.ndarray:
        self._require_fitted()
        n_pairs = len(X) if isinstance(X, pd.DataFrame) else len(self._extract_pair_iter(X))
        return np.tile(self._severity_fallback_priors, (n_pairs, 1))


class LogisticRegressionDDI(ClassicalDDIModel):
    """Standardized L2 logistic regression for binary DDI and 3-class severity."""

    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 500,
        seed: int = SEED,
    ) -> None:
        super().__init__(seed=seed)
        if C <= 0.0:
            raise ValueError(f"C must be > 0, got {C}.")
        self.C: float = float(C)
        self.max_iter: int = int(max_iter)

    def _build_pipeline(self) -> Pipeline:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    _make_logistic_regression(
                        alpha=1.0 / self.C,
                        max_iter=self.max_iter,
                        class_weight="balanced",
                        random_state=self.seed,
                    ),
                ),
            ]
        )

    def fit(
        self,
        X_train: np.ndarray,
        y_bin_train: np.ndarray,
        y_sev_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_bin_val: np.ndarray | None = None,
    ) -> LogisticRegressionDDI:
        """Fit binary DDI and positive-only 3-class severity logistic regression models."""
        del X_val, y_bin_val
        X_arr = np.asarray(X_train, dtype=np.float32)
        y_bin = np.asarray(y_bin_train, dtype=np.int64).ravel()

        self.binary_model = self._build_pipeline()
        self.binary_model.fit(X_arr, y_bin)

        X_pos, y_pos, classes = _positive_severity_subset(X_arr, y_sev_train)
        self._severity_fallback_priors = _class_priors_from_severity(y_sev_train)
        self._severity_classes = classes
        if classes.size >= 2:
            self.severity_model = self._build_pipeline()
            self.severity_model.fit(X_pos, y_pos)
        else:
            self.severity_model = None

        self.calibrator = None
        self.regime_calibrator = None
        self.is_fitted_ = True
        return self

    def _predict_raw_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        return np.asarray(self.binary_model.predict_proba(X_arr)[:, 1], dtype=np.float64)

    def predict_severity_proba(self, X: np.ndarray) -> np.ndarray:
        self._require_fitted()
        X_arr = np.asarray(X, dtype=np.float32)
        if self.severity_model is None:
            return np.tile(self._severity_fallback_priors, (X_arr.shape[0], 1))
        raw = self.severity_model.predict_proba(X_arr)
        classes = np.asarray(self.severity_model.named_steps["clf"].classes_, dtype=np.int64)
        return _expand_severity_probs(raw, classes)


class RandomForestDDI(ClassicalDDIModel):
    """Balanced-subsample Random Forest for binary DDI and 3-class severity."""

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        major_class_boost: float = 2.0,
        n_jobs: int = -1,
        seed: int = SEED,
    ) -> None:
        super().__init__(seed=seed)
        if major_class_boost <= 0.0:
            raise ValueError(f"major_class_boost must be > 0, got {major_class_boost}.")
        self.n_estimators: int = int(n_estimators)
        self.max_depth: int | None = max_depth
        self.min_samples_leaf: int = int(min_samples_leaf)
        self.major_class_boost: float = float(major_class_boost)
        self.n_jobs: int = int(n_jobs)

    def _build_forest(self) -> RandomForestClassifier:
        return RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            class_weight="balanced_subsample",
            n_jobs=self.n_jobs,
            random_state=self.seed,
        )

    def fit(
        self,
        X_train: np.ndarray,
        y_bin_train: np.ndarray,
        y_sev_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_bin_val: np.ndarray | None = None,
    ) -> RandomForestDDI:
        """Fit Random Forest classifiers for binary DDI and positive-only 3-class severity."""
        del X_val, y_bin_val
        X_arr = np.asarray(X_train, dtype=np.float32)
        y_bin = np.asarray(y_bin_train, dtype=np.int64).ravel()

        self.binary_model = self._build_forest()
        self.binary_model.fit(X_arr, y_bin)

        X_pos, y_pos, classes = _positive_severity_subset(X_arr, y_sev_train)
        self._severity_fallback_priors = _class_priors_from_severity(y_sev_train)
        self._severity_classes = classes
        if classes.size >= 2:
            sample_weights = compute_sample_weight("balanced", y_pos)
            if 2 in classes:
                sample_weights[y_pos == 2] *= self.major_class_boost
            self.severity_model = self._build_forest()
            self.severity_model.fit(X_pos, y_pos, sample_weight=sample_weights)
        else:
            self.severity_model = None

        self.calibrator = None
        self.regime_calibrator = None
        self.is_fitted_ = True
        return self

    def _predict_raw_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        return np.asarray(self.binary_model.predict_proba(X_arr)[:, 1], dtype=np.float64)

    def predict_severity_proba(self, X: np.ndarray) -> np.ndarray:
        self._require_fitted()
        X_arr = np.asarray(X, dtype=np.float32)
        if self.severity_model is None:
            return np.tile(self._severity_fallback_priors, (X_arr.shape[0], 1))
        raw = self.severity_model.predict_proba(X_arr)
        classes = np.asarray(self.severity_model.classes_, dtype=np.int64)
        return _expand_severity_probs(raw, classes)


class XGBoostDDI(ClassicalDDIModel):
    """Histogram XGBoost model for binary DDI and 3-class severity with direct SHAP support."""

    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        use_gpu: bool = False,
        early_stopping_rounds: int | None = None,
        major_class_boost: float = 2.0,
        n_jobs: int = -1,
        seed: int = SEED,
    ) -> None:
        super().__init__(seed=seed)
        if major_class_boost <= 0.0:
            raise ValueError(f"major_class_boost must be > 0, got {major_class_boost}.")
        self.n_estimators: int = int(n_estimators)
        self.max_depth: int = int(max_depth)
        self.learning_rate: float = float(learning_rate)
        self.subsample: float = float(subsample)
        self.colsample_bytree: float = float(colsample_bytree)
        self.use_gpu: bool = bool(use_gpu)
        self.early_stopping_rounds: int | None = early_stopping_rounds
        self.major_class_boost: float = float(major_class_boost)
        self.n_jobs: int = int(n_jobs)
        self.binary_model: XGBClassifier | None = None
        self.severity_model: XGBClassifier | None = None

    def fit(
        self,
        X_train: np.ndarray,
        y_bin_train: np.ndarray,
        y_sev_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_bin_val: np.ndarray | None = None,
    ) -> XGBoostDDI:
        """Fit binary XGBClassifier (with ``scale_pos_weight``) and 3-class severity XGBClassifier."""
        X_arr = np.asarray(X_train, dtype=np.float32)
        y_bin = np.asarray(y_bin_train, dtype=np.int64).ravel()

        n_pos = int(np.sum(y_bin == 1))
        n_neg = int(np.sum(y_bin == 0))
        scale_pos_weight = float(n_neg / max(n_pos, 1)) if n_neg > 0 else 1.0
        device = "cuda" if self.use_gpu else "cpu"

        has_val = X_val is not None and y_bin_val is not None
        binary_kwargs: dict[str, Any] = {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "tree_method": "hist",
            "device": device,
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "scale_pos_weight": scale_pos_weight,
            "n_jobs": self.n_jobs,
            "random_state": self.seed,
        }
        if has_val and self.early_stopping_rounds is not None:
            binary_kwargs["early_stopping_rounds"] = int(self.early_stopping_rounds)

        self.binary_model = XGBClassifier(**binary_kwargs)
        if has_val:
            X_val_arr = np.asarray(X_val, dtype=np.float32)
            y_val_arr = np.asarray(y_bin_val, dtype=np.int64).ravel()
            self.binary_model.fit(
                X_arr,
                y_bin,
                eval_set=[(X_val_arr, y_val_arr)],
                verbose=False,
            )
        else:
            self.binary_model.fit(X_arr, y_bin)

        X_pos, y_pos, classes = _positive_severity_subset(X_arr, y_sev_train)
        self._severity_fallback_priors = _class_priors_from_severity(y_sev_train)
        self._severity_classes = classes
        if classes.size >= 2:
            # Remap to contiguous [0..K-1] so multi:softprob succeeds even on partial subsets.
            class_to_local = {int(c): idx for idx, c in enumerate(classes.tolist())}
            y_local = np.array([class_to_local[int(v)] for v in y_pos], dtype=np.int64)
            sample_weights = compute_sample_weight("balanced", y_local)
            if 2 in class_to_local:
                sample_weights[y_local == class_to_local[2]] *= self.major_class_boost

            self.severity_model = XGBClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                tree_method="hist",
                device=device,
                objective="multi:softprob",
                num_class=int(classes.size),
                eval_metric="mlogloss",
                n_jobs=self.n_jobs,
                random_state=self.seed,
            )
            self.severity_model.fit(X_pos, y_local, sample_weight=sample_weights)
        else:
            self.severity_model = None

        self.calibrator = None
        self.regime_calibrator = None
        self.is_fitted_ = True
        return self

    def _predict_raw_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.binary_model is not None
        X_arr = np.asarray(X, dtype=np.float32)
        return np.asarray(self.binary_model.predict_proba(X_arr)[:, 1], dtype=np.float64)

    def predict_severity_proba(self, X: np.ndarray) -> np.ndarray:
        self._require_fitted()
        X_arr = np.asarray(X, dtype=np.float32)
        if self.severity_model is None:
            return np.tile(self._severity_fallback_priors, (X_arr.shape[0], 1))
        raw = self.severity_model.predict_proba(X_arr)
        return _expand_severity_probs(raw, self._severity_classes)

    @classmethod
    def load(cls, path: Path) -> XGBoostDDI:
        """Load a persisted ``XGBoostDDI`` artifact, switching GPU boosters to CPU when local."""
        model = super().load(path)
        if model.use_gpu and not _cuda_available():
            model.use_gpu = False
            if model.binary_model is not None:
                model.binary_model.set_params(device="cpu")
            if model.severity_model is not None:
                model.severity_model.set_params(device="cpu")
        return model
