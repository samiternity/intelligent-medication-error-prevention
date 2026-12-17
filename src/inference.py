"""Unified CPU inference engine for multi-drug DDI screening, guardrails, XAI, and swap simulation."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch, Data

from src import SEVERITY_LABELS
from src.catalog import (
    BUILTIN_CLINICAL_DRUGS,
    INORGANIC_SALT_SMILES_OVERRIDES,
    normalize_drug_name,
    resolve_brand_alias,
)
from src.evaluate import (
    PlattCalibrator,
    RegimeCalibrator,
    TemperatureCalibrator,
    compute_risk_index,
)
from src.explainability import (
    PairExplanation,
    explain_pair_gnn_attention,
    explain_pair_shap,
    render_pair_explanation_svgs,
)
from src.features import (
    CHEMBERTA_PCA_DIM,
    ENRICHED_PAIR_FEATURE_DIM,
    PAIR_FEATURE_DIM,
    DrugFeatures,
    combine_enriched_pair_features,
    combine_pair_features,
    compute_drug_features,
    nearest_train_tanimoto,
    sanitize_smiles,
    smiles_to_pyg_data,
    tanimoto_similarity,
)
from src.guardrails import (
    DEFAULT_ATC_CLASS_DESCRIPTIONS,
    GuardrailReport,
    analyze_regimen_guardrails,
    check_pair_clinical_contraindication,
)
from src.models_classical import XGBoostDDI
from src.models_gnn import HybridEnsembleScorer, SiameseMolecularGNN, load_gnn_checkpoint
from src.recommender import (
    AlternativeRecommendation,
    PairRiskPrediction,
    find_atc_candidates,
    recommend_safer_alternatives,
)

logger = logging.getLogger(__name__)

MODEL_MODE_HYBRID: str = "Hybrid (XGBoost + GATv2)"
MODEL_MODE_XGB: str = "XGBoost (ECFP4)"
MODEL_MODE_GATV2: str = "Siamese GATv2 (PyG)"
MODEL_MODE_GIN: str = "Siamese GIN (PyG)"

SUPPORTED_MODEL_MODES: tuple[str, ...] = (
    MODEL_MODE_HYBRID,
    MODEL_MODE_XGB,
    MODEL_MODE_GATV2,
    MODEL_MODE_GIN,
)

REGIME_S0: str = "S0 (In-Distribution)"
REGIME_S1: str = "S1 (Half-Cold)"
REGIME_S2: str = "S2 (Full-Cold / Novel)"

MAJOR_RECOMMENDATION_RISK_THRESHOLD: float = 0.45

CLINICAL_PRESETS: dict[str, dict[str, Any]] = {
    "Clarithromycin + Simvastatin (Major CYP3A4 DDI)": {
        "drugs": ["Clarithromycin", "Simvastatin"],
        "description": (
            "Classic Major CYP3A4 inhibition increasing statin myopathy risk; "
            "recommends Pravastatin as a safer oral alternative."
        ),
        "expected_highlight": "Major CYP3A4 DDI & Safer Substitute",
    },
    "Warfarin + Aspirin (Major Bleeding DDI)": {
        "drugs": ["Warfarin", "Aspirin"],
        "description": (
            "Classic Major anticoagulant-antiplatelet bleeding interaction; highlights "
            "coumarin/salicylate substructures and recommends Acetaminophen with dose guidance."
        ),
        "expected_highlight": "Major Bleeding DDI & Safer Substitute",
    },
    "Sildenafil + Nitroglycerin (Severe Hypotension DDI)": {
        "drugs": ["Sildenafil", "Nitroglycerin"],
        "description": (
            "Contraindicated PDE5 inhibitor + organic nitrate combination causing "
            "life-threatening vasodilation and severe hypotension."
        ),
        "expected_highlight": "Major Severe Hypotension DDI",
    },
    "Ibuprofen + Naproxen (ATC M01AE Duplicate Therapy)": {
        "drugs": ["Ibuprofen", "Naproxen"],
        "description": (
            "Therapeutic duplication of two propionic acid derivative NSAIDs sharing "
            "WHO ATC Level-4 subgroup M01AE."
        ),
        "expected_highlight": "ATC M01AE Duplicate Therapy",
    },
    "Hydralazine + Hydroxyzine (ISMP LASA Name-Confusion)": {
        "drugs": ["Hydralazine", "Hydroxyzine"],
        "description": (
            "High-alert ISMP Look-Alike Sound-Alike pair (antihypertensive vs. anxiolytic) "
            "flagged by phonetic and orthographic guardrails."
        ),
        "expected_highlight": "ISMP LASA Name-Confusion Warning",
    },
    "5-Drug Polypharmacy Stress Test": {
        "drugs": ["Warfarin", "Aspirin", "Ibuprofen", "Simvastatin", "Omeprazole"],
        "description": (
            "Full 5-drug regimen evaluating all 10 unordered pairs, guardrails, "
            "safer ATC substitutes, and RDKit XAI within the <2.0s CPU latency budget."
        ),
        "expected_highlight": "Polypharmacy Screening (10 Pairs)",
    },
}

# Curated DDInter reference severities used ONLY when local artifacts are not yet downloaded.
_FALLBACK_REFERENCE_SEVERITIES: dict[tuple[str, str], str] = {
    ("aspirin", "warfarin"): "Major",
    ("nitroglycerin", "sildenafil"): "Major",
    ("ibuprofen", "warfarin"): "Major",
    ("naproxen", "warfarin"): "Major",
    ("diclofenac", "warfarin"): "Major",
    ("meloxicam", "warfarin"): "Major",
    ("clopidogrel", "warfarin"): "Major",
    ("amiodarone", "warfarin"): "Major",
    ("amiodarone", "simvastatin"): "Major",
    ("clopidogrel", "omeprazole"): "Major",
    ("aspirin", "ibuprofen"): "Moderate",
    ("aspirin", "naproxen"): "Moderate",
    ("ibuprofen", "naproxen"): "Moderate",
    ("aspirin", "clopidogrel"): "Moderate",
    ("omeprazole", "warfarin"): "Moderate",
    ("simvastatin", "warfarin"): "Moderate",
    ("celecoxib", "warfarin"): "Moderate",
    ("amlodipine", "simvastatin"): "Moderate",
    ("ibuprofen", "lisinopril"): "Moderate",
    ("lisinopril", "naproxen"): "Moderate",
    ("acetaminophen", "warfarin"): "Minor",
    ("acetaminophen", "aspirin"): "Minor",
    ("acetaminophen", "ibuprofen"): "Minor",
    ("acetaminophen", "naproxen"): "Minor",
    ("pantoprazole", "warfarin"): "Minor",
    ("clopidogrel", "pantoprazole"): "Minor",
    ("pravastatin", "warfarin"): "Minor",
    ("rosuvastatin", "warfarin"): "Minor",
}

_FALLBACK_SEVERITY_PROFILES: dict[str, tuple[float, tuple[float, float, float]]] = {
    "Major": (0.93, (0.04, 0.14, 0.82)),
    "Moderate": (0.72, (0.14, 0.70, 0.16)),
    "Minor": (0.24, (0.76, 0.20, 0.04)),
}


@dataclass(frozen=True)
class DrugRegimeBadge:
    """Metadata and generalization-split status for a single drug in the catalog or regimen."""

    drug_name: str
    canonical_smiles: str
    split: str
    train_degree: int
    atc_codes: list[str]


@dataclass(frozen=True)
class PairAnalysis:
    """Calibrated pairwise DDI prediction, severity breakdown, Risk Index, and cold-start badge."""

    drug_a: str
    drug_b: str
    regime_badge: str
    ddi_prob: float
    severity_probs: tuple[float, float, float]
    severity_label: str
    risk_index: float
    model_used: str
    known_ddinter_severity: str | None
    min_train_tanimoto: float = 1.0
    confidence_tier: str = "Warm (S0)"
    clinical_mechanism: str | None = None
    ood_low_confidence: bool = False


@dataclass(frozen=True)
class RegimenScreeningResult:
    """Complete multi-drug safety screening report for a 2-5 drug medication Regimen."""

    drugs: list[str]
    drug_badges: list[DrugRegimeBadge]
    pair_analyses: list[PairAnalysis]
    guardrails: GuardrailReport
    recommendations: dict[str, list[AlternativeRecommendation]]
    latency_ms: float


def _canonical_pair_names(drug_a: str, drug_b: str) -> tuple[str, str]:
    """Return an unordered drug pair in deterministic canonical order."""
    if (drug_a.lower(), drug_a) <= (drug_b.lower(), drug_b):
        return (drug_a, drug_b)
    return (drug_b, drug_a)


def _pair_key(drug_a: str, drug_b: str) -> tuple[str, str]:
    """Return a canonical lowercase unordered pair key."""
    a = drug_a.strip().lower()
    b = drug_b.strip().lower()
    return (a, b) if a <= b else (b, a)


def _determine_regime_badge(split_a: str, split_b: str) -> str:
    """Map two drugs' training split tags into S0 (Warm), S1 (Half-Cold), or S2 (Full-Cold)."""
    in_train_a = split_a == "train"
    in_train_b = split_b == "train"
    if in_train_a and in_train_b:
        return REGIME_S0
    if in_train_a or in_train_b:
        return REGIME_S1
    return REGIME_S2


def _regime_key(regime_badge: str) -> str:
    """Map a display regime badge string to its short calibrator key ('S0', 'S1', or 'S2')."""
    if regime_badge == REGIME_S0:
        return "S0"
    if regime_badge == REGIME_S1:
        return "S1"
    return "S2"


def _compute_confidence_tier(regime: str, known_sev: str | None) -> str:
    """Derive human-readable OOD trust tier from DDInter lookup and generalization regime."""
    if known_sev is not None:
        return "Known DDInter"
    if regime == REGIME_S0:
        return "Warm (S0)"
    if regime == REGIME_S1:
        return "Half-Cold (S1)"
    return "Cold (S2) — verify manually"


def _normalize_severity_tuple(probs: np.ndarray | tuple[float, float, float]) -> tuple[float, float, float]:
    """Clip and normalize a 3-element severity vector so probabilities sum cleanly to 1.0."""
    arr = np.clip(np.asarray(probs, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if arr.size != 3:
        raise ValueError(f"Expected 3 severity probabilities, got shape {arr.shape}.")
    total = float(arr.sum())
    if total <= 0.0:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    arr = arr / total
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _parse_pipe_codes(raw_value: Any) -> list[str]:
    """Parse a pipe-delimited ATC string or list into sorted unique uppercase codes."""
    if raw_value is None or (isinstance(raw_value, float) and np.isnan(raw_value)):
        return []
    if isinstance(raw_value, (list, tuple, set)):
        items = [str(v).strip().upper() for v in raw_value if str(v).strip()]
    else:
        items = [part.strip().upper() for part in str(raw_value).split("|") if part.strip()]
    return sorted(set(items))


def _load_calibrator_from_entry(
    entry: dict[str, Any] | None,
) -> PlattCalibrator | TemperatureCalibrator | None:
    """Restore a Platt or Temperature calibrator from a serialized JSON dictionary."""
    if not isinstance(entry, dict):
        return None
    if "platt" in entry and isinstance(entry["platt"], dict):
        try:
            return PlattCalibrator.from_dict(entry["platt"])
        except Exception as exc:
            logger.warning("Failed to restore PlattCalibrator: %s", exc)
    if "temperature" in entry and isinstance(entry["temperature"], dict):
        try:
            return TemperatureCalibrator.from_dict(entry["temperature"])
        except Exception as exc:
            logger.warning("Failed to restore TemperatureCalibrator: %s", exc)
    method = entry.get("method")
    if method == "platt":
        return PlattCalibrator.from_dict(entry)
    if method == "temperature":
        return TemperatureCalibrator.from_dict(entry)
    return None


def _load_regime_calibrator_from_entry(entry: dict[str, Any] | None) -> RegimeCalibrator | None:
    """Restore a RegimeCalibrator from a serialized GNN calibrator entry when present."""
    if not isinstance(entry, dict):
        return None
    rc_data = entry.get("regime_calibrator")
    if isinstance(rc_data, dict):
        try:
            return RegimeCalibrator.from_dict(rc_data)
        except Exception as exc:
            logger.warning("Failed to restore RegimeCalibrator: %s", exc)
    return None


class IMEPInferenceEngine:
    """End-to-end CPU inference engine combining ML models, guardrails, ATC swaps, and XAI.

    Loads trained Kaggle artifacts from ``artifacts_dir`` when available and falls back
    cleanly to ``BUILTIN_CLINICAL_DRUGS`` plus a strictly order-invariant clinical reference
    scorer when model artifacts have not yet been downloaded.
    """

    def __init__(self, artifacts_dir: Path | str = Path("artifacts")) -> None:
        self.artifacts_dir: Path = Path(artifacts_dir)
        self._catalog: dict[str, DrugRegimeBadge] = {}
        self._catalog_atc: dict[str, list[str]] = {}
        self._atc_descriptions: dict[str, str] = dict(DEFAULT_ATC_CLASS_DESCRIPTIONS)
        self._known_ddi_lookup: dict[tuple[str, str], str] = {}
        self._using_builtin_catalog: bool = False

        # Trained model artifacts (populated when present under artifacts_dir/models)
        self._xgb_model: XGBoostDDI | None = None
        self._gatv2_model: SiameseMolecularGNN | None = None
        self._gin_model: SiameseMolecularGNN | None = None
        self._gatv2_calibrator: PlattCalibrator | TemperatureCalibrator | None = None
        self._gin_calibrator: PlattCalibrator | TemperatureCalibrator | None = None
        self._gatv2_regime_calibrator: RegimeCalibrator | None = None
        self._gin_regime_calibrator: RegimeCalibrator | None = None
        self._hybrid_scorer: HybridEnsembleScorer = HybridEnsembleScorer(alpha=0.5)

        # Optional ChemBERTa PCA-64 embeddings and lazy training-drug index for OOD Tanimoto
        self._chemberta_embeddings: dict[str, np.ndarray] = {}
        self._train_fps: np.ndarray | None = None
        self._train_drug_names: list[str] = []
        self._train_chemberta: np.ndarray | None = None

        # In-memory performance caches (features, PyG graphs, GNN embeddings, pair scores, SHAP)
        self._feature_cache: dict[str, DrugFeatures] = {}
        self._graph_cache: dict[str, Data] = {}
        self._gnn_embed_cache: dict[str, dict[str, torch.Tensor]] = {"gatv2": {}, "gin": {}}
        self._pair_cache: dict[tuple[str, str, str], PairAnalysis] = {}
        self._explanation_cache: dict[tuple[str, str, str], PairExplanation] = {}

        self._load_catalog_and_reference()
        self._load_models()

    @property
    def has_trained_models(self) -> bool:
        """Return True if at least one trained ML model artifact was loaded from disk."""
        return any(
            model is not None
            for model in (self._xgb_model, self._gatv2_model, self._gin_model)
        )

    @property
    def loaded_models(self) -> dict[str, bool]:
        """Return availability flags for each trained model artifact."""
        return {
            "xgboost": self._xgb_model is not None,
            "siamese_gatv2": self._gatv2_model is not None,
            "siamese_gin": self._gin_model is not None,
            "hybrid": self._xgb_model is not None and self._gatv2_model is not None,
        }

    @property
    def atc_class_descriptions(self) -> dict[str, str]:
        """Return merged WHO ATC prefix descriptions."""
        return dict(self._atc_descriptions)

    @property
    def hybrid_alpha(self) -> float:
        """Return the XGBoost blending weight used by the Hybrid ensemble."""
        return float(self._hybrid_scorer.alpha)

    def _load_catalog_and_reference(self) -> None:
        """Load drug catalog, ATC descriptions, and optional DDInter lookup with built-in fallback."""
        atc_desc_path = self.artifacts_dir / "atc_class_descriptions.json"
        if atc_desc_path.exists():
            try:
                loaded_desc = json.loads(atc_desc_path.read_text(encoding="utf-8"))
                if isinstance(loaded_desc, dict):
                    for code, desc in loaded_desc.items():
                        self._atc_descriptions[str(code).strip().upper()] = str(desc).strip()
            except (OSError, ValueError) as exc:
                logger.warning("Could not read %s: %s", atc_desc_path, exc)

        catalog_path = self.artifacts_dir / "drug_catalog.parquet"
        if catalog_path.exists():
            try:
                df = pd.read_parquet(catalog_path)
                for row in df.to_dict(orient="records"):
                    name = str(row.get("drug_name", "") or "").strip()
                    raw_smi = str(row.get("smiles", "") or "").strip()
                    if not name or not raw_smi:
                        continue
                    canonical = sanitize_smiles(raw_smi)
                    if canonical is None:
                        continue
                    split_val = str(row.get("split", "") or "").strip().lower()
                    if split_val not in {"train", "val", "test", "unseen"}:
                        deg_fallback = int(row.get("train_degree", row.get("degree", 0)) or 0)
                        split_val = "train" if deg_fallback > 0 else "unseen"
                    train_deg = int(row.get("train_degree", row.get("degree", 0)) or 0)
                    atc_codes = _parse_pipe_codes(row.get("atc_codes", ""))
                    override_smi = INORGANIC_SALT_SMILES_OVERRIDES.get(name.strip().lower())
                    if override_smi is not None:
                        canonical = sanitize_smiles(override_smi) or override_smi
                    self._add_catalog_entry(
                        DrugRegimeBadge(
                            drug_name=name,
                            canonical_smiles=canonical,
                            split=split_val,
                            train_degree=train_deg,
                            atc_codes=atc_codes,
                        )
                    )
            except Exception as exc:
                logger.warning("Failed loading %s; falling back to built-in catalog: %s", catalog_path, exc)

        if not self._catalog:
            self._using_builtin_catalog = True
            for name, meta in BUILTIN_CLINICAL_DRUGS.items():
                canonical = sanitize_smiles(str(meta["smiles"]))
                if canonical is None:
                    continue
                self._add_catalog_entry(
                    DrugRegimeBadge(
                        drug_name=name,
                        canonical_smiles=canonical,
                        split="train",
                        train_degree=12,
                        atc_codes=sorted(set(meta["atc_codes"])),
                    )
                )
        else:
            # Ensure core clinical demo drugs are always resolvable even if spelled with USAN/INN variants.
            for name, meta in BUILTIN_CLINICAL_DRUGS.items():
                key = name.lower()
                if key in self._catalog:
                    existing = self._catalog[key]
                    if not existing.atc_codes:
                        self._add_catalog_entry(
                            DrugRegimeBadge(
                                drug_name=existing.drug_name,
                                canonical_smiles=existing.canonical_smiles,
                                split=existing.split,
                                train_degree=existing.train_degree,
                                atc_codes=sorted(set(meta["atc_codes"])),
                            )
                        )
                    continue
                canonical = sanitize_smiles(str(meta["smiles"]))
                if canonical is not None:
                    self._add_catalog_entry(
                        DrugRegimeBadge(
                            drug_name=name,
                            canonical_smiles=canonical,
                            split="unseen",
                            train_degree=0,
                            atc_codes=sorted(set(meta["atc_codes"])),
                        )
                    )

        lookup_path = self.artifacts_dir / "known_ddi_lookup.parquet"
        if lookup_path.exists():
            try:
                ref_df = pd.read_parquet(lookup_path)
                for row in ref_df.itertuples(index=False):
                    drug_a = str(getattr(row, "drug_a", "")).strip()
                    drug_b = str(getattr(row, "drug_b", "")).strip()
                    sev = str(getattr(row, "severity_label", "")).strip().title()
                    if drug_a and drug_b and sev in SEVERITY_LABELS:
                        self._known_ddi_lookup[_pair_key(drug_a, drug_b)] = sev
            except Exception as exc:
                logger.warning("Could not load %s: %s", lookup_path, exc)

        chemberta_path = self.artifacts_dir / "chemberta_embeddings.npz"
        if chemberta_path.exists():
            try:
                with np.load(chemberta_path, allow_pickle=False) as npz:
                    if "drug_names" in npz.files and "embeddings" in npz.files:
                        names_arr = npz["drug_names"]
                        embs_arr = np.asarray(npz["embeddings"], dtype=np.float32)
                        if embs_arr.ndim == 2 and embs_arr.shape[1] == CHEMBERTA_PCA_DIM:
                            for dname, emb in zip(names_arr, embs_arr, strict=False):
                                self._chemberta_embeddings[str(dname).strip().lower()] = emb
                    else:
                        for key in npz.files:
                            arr = np.asarray(npz[key], dtype=np.float32).reshape(-1)
                            if arr.size == CHEMBERTA_PCA_DIM:
                                self._chemberta_embeddings[str(key).strip().lower()] = arr
            except Exception as exc:
                logger.warning("Could not load %s: %s", chemberta_path, exc)

    def _add_catalog_entry(self, badge: DrugRegimeBadge) -> None:
        """Insert or update a drug entry in the case-insensitive catalog and ATC lookup."""
        key = badge.drug_name.strip().lower()
        self._catalog[key] = badge
        self._catalog_atc[badge.drug_name] = list(badge.atc_codes)

    def _load_models(self) -> None:
        """Load trained XGBoost, Siamese GNN, calibrator, and hybrid ensemble artifacts if present."""
        models_dir = self.artifacts_dir / "models"
        if not models_dir.exists():
            return

        xgb_path = models_dir / "xgb_ddi.joblib"
        if xgb_path.exists():
            try:
                xgb_model = XGBoostDDI.load(xgb_path)
                # Backward compatibility with v1 pickled XGBoostDDI artifacts lacking regime_calibrator.
                if not hasattr(xgb_model, "regime_calibrator"):
                    xgb_model.regime_calibrator = None
                # Use single-threaded prediction on CPU to avoid thread-pool overhead on small batches.
                if xgb_model.binary_model is not None:
                    xgb_model.binary_model.set_params(n_jobs=1, device="cpu")
                if xgb_model.severity_model is not None:
                    xgb_model.severity_model.set_params(n_jobs=1, device="cpu")
                self._xgb_model = xgb_model
            except Exception as exc:
                logger.warning("Failed to load XGBoost artifact %s: %s", xgb_path, exc)

        gat_path = models_dir / "siamese_gatv2.pt"
        if gat_path.exists():
            try:
                self._gatv2_model = load_gnn_checkpoint(gat_path, device="cpu")
            except Exception as exc:
                logger.warning("Failed to load Siamese GATv2 artifact %s: %s", gat_path, exc)

        gin_path = models_dir / "siamese_gin.pt"
        if gin_path.exists():
            try:
                self._gin_model = load_gnn_checkpoint(gin_path, device="cpu")
            except Exception as exc:
                logger.warning("Failed to load Siamese GIN artifact %s: %s", gin_path, exc)

        cal_path = models_dir / "gnn_calibrators.json"
        if cal_path.exists():
            try:
                cal_payload = json.loads(cal_path.read_text(encoding="utf-8"))
                if isinstance(cal_payload, dict):
                    self._gatv2_calibrator = _load_calibrator_from_entry(
                        cal_payload.get("SiameseGATv2")
                    )
                    self._gin_calibrator = _load_calibrator_from_entry(
                        cal_payload.get("SiameseGIN")
                    )
                    self._gatv2_regime_calibrator = _load_regime_calibrator_from_entry(
                        cal_payload.get("SiameseGATv2")
                    )
                    self._gin_regime_calibrator = _load_regime_calibrator_from_entry(
                        cal_payload.get("SiameseGIN")
                    )
            except Exception as exc:
                logger.warning("Failed to load GNN calibrators %s: %s", cal_path, exc)

        hybrid_path = models_dir / "hybrid_ensemble.json"
        if hybrid_path.exists():
            try:
                hybrid_payload = json.loads(hybrid_path.read_text(encoding="utf-8"))
                self._hybrid_scorer = HybridEnsembleScorer.from_dict(hybrid_payload)
            except Exception as exc:
                logger.warning("Failed to load hybrid ensemble config %s: %s", hybrid_path, exc)

    def available_drugs(self) -> list[str]:
        """Return deterministically sorted display names for all drugs in the engine catalog."""
        return sorted((badge.drug_name for badge in self._catalog.values()), key=lambda s: (s.lower(), s))

    def get_drug_badge(self, drug_name: str) -> DrugRegimeBadge:
        """Resolve a drug name or brand alias (case-insensitively) to its catalog ``DrugRegimeBadge``."""
        cleaned = drug_name.strip()
        if not cleaned:
            raise ValueError("Drug name must be non-empty.")
        key = cleaned.lower()
        badge = self._catalog.get(key)
        if badge is not None:
            return badge
        aliased = resolve_brand_alias(cleaned)
        if aliased and aliased in self._catalog:
            return self._catalog[aliased]
        norm = normalize_drug_name(cleaned)
        if norm and norm in self._catalog:
            return self._catalog[norm]
        raise ValueError(f"Unknown drug {drug_name!r}. Select from catalog or register a custom SMILES.")

    def register_custom_smiles(self, name: str, smiles: str) -> DrugRegimeBadge:
        """Validate a user-supplied SMILES string and register it as an unseen S2 cold-start drug."""
        clean_name = " ".join(name.strip().split())
        if not clean_name:
            raise ValueError("Custom drug name must be non-empty.")
        canonical = sanitize_smiles(smiles)
        if canonical is None:
            raise ValueError(f"Invalid SMILES: {smiles!r}")

        badge = DrugRegimeBadge(
            drug_name=clean_name,
            canonical_smiles=canonical,
            split="unseen",
            train_degree=0,
            atc_codes=[],
        )
        key = clean_name.lower()
        # Invalidate any stale pair/explanation caches referencing this custom drug name.
        self._pair_cache = {
            k: v for k, v in self._pair_cache.items() if k[0] != key and k[1] != key
        }
        self._explanation_cache = {
            k: v for k, v in self._explanation_cache.items() if k[0] != key and k[1] != key
        }
        self._add_catalog_entry(badge)
        return badge

    def _get_drug_features(self, canonical_smiles: str) -> DrugFeatures:
        """Fetch or compute cached Morgan ECFP4 + physicochemical descriptors for a SMILES."""
        cached = self._feature_cache.get(canonical_smiles)
        if cached is not None:
            return cached
        feat = compute_drug_features(canonical_smiles)
        self._feature_cache[canonical_smiles] = feat
        return feat

    def _get_drug_graph(self, canonical_smiles: str) -> Data:
        """Fetch or compute cached PyG molecular graph for a SMILES."""
        cached = self._graph_cache.get(canonical_smiles)
        if cached is not None:
            return cached
        graph = smiles_to_pyg_data(canonical_smiles)
        self._graph_cache[canonical_smiles] = graph
        return graph

    def _get_gnn_embedding(
        self,
        backbone: str,
        model: SiameseMolecularGNN,
        canonical_smiles: str,
    ) -> torch.Tensor:
        """Compute and cache a drug's shared Siamese encoder embedding on CPU."""
        cache = self._gnn_embed_cache[backbone]
        cached = cache.get(canonical_smiles)
        if cached is not None:
            return cached
        graph = self._get_drug_graph(canonical_smiles)
        batch = Batch.from_data_list([graph])
        model.eval()
        with torch.no_grad():
            emb = model.encoder(batch, return_attention=False).detach().cpu()
        cache[canonical_smiles] = emb
        return emb

    def _lookup_known_ddinter_severity(self, drug_a: str, drug_b: str) -> str | None:
        """Return DDInter reference severity for an unordered drug pair, if cataloged."""
        key = _pair_key(drug_a, drug_b)
        if self._known_ddi_lookup:
            return self._known_ddi_lookup.get(key)
        if not self.has_trained_models:
            return _FALLBACK_REFERENCE_SEVERITIES.get(key)
        return None

    def _ensure_train_index(self) -> None:
        """Lazily build the training-drug ECFP4 matrix and aligned ChemBERTa matrix."""
        if self._train_fps is not None:
            return
        train_badges = sorted(
            (b for b in self._catalog.values() if b.split == "train"),
            key=lambda b: (b.drug_name.lower(), b.drug_name),
        )
        self._train_drug_names = [b.drug_name for b in train_badges]
        if not train_badges:
            self._train_fps = np.zeros((0, 2048), dtype=np.float32)
            self._train_chemberta = None
            return
        fps = [self._get_drug_features(b.canonical_smiles).fingerprint for b in train_badges]
        self._train_fps = np.stack(fps, axis=0).astype(np.float32)
        if self._chemberta_embeddings:
            self._train_chemberta = np.stack(
                [
                    self._chemberta_embeddings.get(
                        b.drug_name.lower(),
                        np.zeros((CHEMBERTA_PCA_DIM,), dtype=np.float32),
                    )
                    for b in train_badges
                ],
                axis=0,
            ).astype(np.float32)
        else:
            self._train_chemberta = None

    def _get_nearest_train_tanimoto(self, badge: DrugRegimeBadge) -> float:
        """Return max ECFP4 Tanimoto similarity to any training drug (1.0 for train drugs)."""
        if badge.split == "train":
            return 1.0
        self._ensure_train_index()
        if self._train_fps is None or self._train_fps.shape[0] == 0:
            return 0.0
        feat = self._get_drug_features(badge.canonical_smiles)
        sim, _ = nearest_train_tanimoto(feat.fingerprint, self._train_fps)
        return float(sim)

    def _get_chemberta_embedding(self, badge: DrugRegimeBadge) -> np.ndarray:
        """Fetch ChemBERTa PCA-64 embedding or impute via top-5 Tanimoto-weighted average."""
        direct = self._chemberta_embeddings.get(badge.drug_name.lower())
        if direct is not None:
            return direct
        if not self._chemberta_embeddings:
            return np.zeros((CHEMBERTA_PCA_DIM,), dtype=np.float32)
        self._ensure_train_index()
        if (
            self._train_fps is None
            or self._train_fps.shape[0] == 0
            or self._train_chemberta is None
        ):
            return np.zeros((CHEMBERTA_PCA_DIM,), dtype=np.float32)
        fp = self._get_drug_features(badge.canonical_smiles).fingerprint.astype(np.float32)
        inter = self._train_fps @ fp
        union = self._train_fps.sum(axis=1) + float(fp.sum()) - inter
        sims = np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)
        k = min(5, int(sims.shape[0]))
        top_idx = np.argpartition(sims, -k)[-k:]
        weights = np.maximum(sims[top_idx], 0.0)
        w_sum = float(weights.sum())
        if w_sum <= 1e-12:
            return np.zeros((CHEMBERTA_PCA_DIM,), dtype=np.float32)
        imputed = (weights[:, None] * self._train_chemberta[top_idx]).sum(axis=0) / w_sum
        return imputed.astype(np.float32)

    def _build_xgb_pair_vector(
        self,
        ba: DrugRegimeBadge,
        bb: DrugRegimeBadge,
    ) -> np.ndarray:
        """Build 6155-dim or 6395-dim enriched pair vector matching the loaded XGBoost model."""
        expected_dim = PAIR_FEATURE_DIM
        if self._xgb_model is not None and self._xgb_model.binary_model is not None:
            expected_dim = int(
                getattr(self._xgb_model.binary_model, "n_features_in_", PAIR_FEATURE_DIM)
            )
        feat_a = self._get_drug_features(ba.canonical_smiles)
        feat_b = self._get_drug_features(bb.canonical_smiles)
        if expected_dim == ENRICHED_PAIR_FEATURE_DIM:
            ea = replace(
                feat_a,
                atc_codes=list(ba.atc_codes),
                chemberta_emb=self._get_chemberta_embedding(ba),
            )
            eb = replace(
                feat_b,
                atc_codes=list(bb.atc_codes),
                chemberta_emb=self._get_chemberta_embedding(bb),
            )
            return combine_enriched_pair_features(ea, eb)
        return combine_pair_features(feat_a, feat_b)

    def _predict_xgb_batch(
        self,
        badges_pairs: list[tuple[DrugRegimeBadge, DrugRegimeBadge]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized calibrated XGBoost binary + 3-class severity inference for a batch of pairs."""
        assert self._xgb_model is not None
        X = np.stack(
            [self._build_xgb_pair_vector(ba, bb) for ba, bb in badges_pairs],
            axis=0,
        ).astype(np.float32)
        regime_keys = [_regime_key(_determine_regime_badge(ba.split, bb.split)) for ba, bb in badges_pairs]
        unique_regimes = set(regime_keys)
        if len(unique_regimes) == 1:
            reg_key = next(iter(unique_regimes))
            ddi_probs = np.asarray(
                self._xgb_model.predict_proba(X, regime=reg_key), dtype=np.float64
            ).reshape(-1)
        else:
            ddi_probs = np.empty((len(badges_pairs),), dtype=np.float64)
            for reg_key in unique_regimes:
                idxs = [i for i, rk in enumerate(regime_keys) if rk == reg_key]
                ddi_probs[idxs] = np.asarray(
                    self._xgb_model.predict_proba(X[idxs], regime=reg_key), dtype=np.float64
                ).reshape(-1)
        sev_probs = np.asarray(self._xgb_model.predict_severity_proba(X), dtype=np.float64)
        return np.clip(ddi_probs, 0.0, 1.0), sev_probs

    def _predict_gnn_batch(
        self,
        backbone: str,
        model: SiameseMolecularGNN,
        calibrator: PlattCalibrator | TemperatureCalibrator | None,
        badges_pairs: list[tuple[DrugRegimeBadge, DrugRegimeBadge]],
        regime_calibrator: RegimeCalibrator | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized Siamese GNN inference reusing cached per-drug encoder embeddings."""
        emb_a = torch.cat(
            [self._get_gnn_embedding(backbone, model, ba.canonical_smiles) for ba, _ in badges_pairs],
            dim=0,
        )
        emb_b = torch.cat(
            [self._get_gnn_embedding(backbone, model, bb.canonical_smiles) for _, bb in badges_pairs],
            dim=0,
        )
        model.eval()
        with torch.no_grad():
            out = model.score_embeddings(emb_a, emb_b)
            ddi_logits = out["ddi_logit"]
            sev_logits = out["severity_logits"]
            raw_probs = torch.sigmoid(ddi_logits).detach().cpu().numpy().astype(np.float64).reshape(-1)
            sev_probs = torch.softmax(sev_logits, dim=-1).detach().cpu().numpy().astype(np.float64)

        if regime_calibrator is not None:
            regime_keys = [
                _regime_key(_determine_regime_badge(ba.split, bb.split)) for ba, bb in badges_pairs
            ]
            cal_probs = np.empty_like(raw_probs)
            for reg_key in set(regime_keys):
                idxs = [i for i, rk in enumerate(regime_keys) if rk == reg_key]
                cal_probs[idxs] = regime_calibrator.transform(raw_probs[idxs], regime=reg_key)
        elif calibrator is not None:
            cal_probs = calibrator.transform(raw_probs)
        else:
            cal_probs = raw_probs
        return np.clip(cal_probs, 0.0, 1.0), sev_probs

    def _predict_fallback_pair(
        self,
        badge_a: DrugRegimeBadge,
        badge_b: DrugRegimeBadge,
    ) -> tuple[float, tuple[float, float, float]]:
        """Deterministic, strictly order-invariant clinical reference + structural fallback scorer."""
        ref_sev = _FALLBACK_REFERENCE_SEVERITIES.get(_pair_key(badge_a.drug_name, badge_b.drug_name))
        if ref_sev is not None:
            return _FALLBACK_SEVERITY_PROFILES[ref_sev]

        feat_a = self._get_drug_features(badge_a.canonical_smiles)
        feat_b = self._get_drug_features(badge_b.canonical_smiles)
        tan = tanimoto_similarity(feat_a.fingerprint, feat_b.fingerprint)

        # Strictly symmetric physicochemical complementarity score in [0, 1].
        mw_sum = float(feat_a.descriptors[0] + feat_b.descriptors[0])
        logp_sum = float(feat_a.descriptors[1] + feat_b.descriptors[1])
        mw_term = float(np.clip(mw_sum / 1200.0, 0.0, 1.0))
        logp_term = float(np.clip((logp_sum + 2.0) / 14.0, 0.0, 1.0))

        ddi_prob = float(np.clip(0.14 + 0.24 * tan + 0.08 * mw_term + 0.06 * logp_term, 0.08, 0.48))
        p_major = float(np.clip(0.06 + 0.14 * tan, 0.05, 0.22))
        p_mod = float(np.clip(0.24 + 0.22 * logp_term, 0.20, 0.46))
        p_minor = float(max(0.10, 1.0 - p_major - p_mod))
        return ddi_prob, _normalize_severity_tuple((p_minor, p_mod, p_major))

    def _validate_model_mode(self, model_mode: str) -> str:
        """Validate requested model mode string."""
        if model_mode not in SUPPORTED_MODEL_MODES:
            raise ValueError(
                f"Unsupported model_mode {model_mode!r}; expected one of {SUPPORTED_MODEL_MODES}."
            )
        return model_mode

    def _score_pairs_batch(
        self,
        pairs: list[tuple[str, str]],
        model_mode: str,
    ) -> list[PairAnalysis]:
        """Score a batch of drug pairs with caching, vectorized model execution, and order invariance."""
        mode = self._validate_model_mode(model_mode)
        resolved_pairs: list[tuple[DrugRegimeBadge, DrugRegimeBadge, tuple[str, str, str]]] = []
        uncached_indices: list[int] = []
        uncached_badges: list[tuple[DrugRegimeBadge, DrugRegimeBadge]] = []
        seen_uncached_keys: dict[tuple[str, str, str], int] = {}

        for drug_a, drug_b in pairs:
            raw_a = self.get_drug_badge(drug_a)
            raw_b = self.get_drug_badge(drug_b)
            if raw_a.drug_name.lower() == raw_b.drug_name.lower():
                raise ValueError(f"Drug pair must contain two distinct drugs, got {raw_a.drug_name!r}.")
            canon_a, canon_b = _canonical_pair_names(raw_a.drug_name, raw_b.drug_name)
            ba = raw_a if raw_a.drug_name == canon_a else raw_b
            bb = raw_b if raw_a.drug_name == canon_a else raw_a
            ckey = (ba.drug_name.lower(), bb.drug_name.lower(), mode)
            resolved_pairs.append((ba, bb, ckey))
            if ckey not in self._pair_cache and ckey not in seen_uncached_keys:
                seen_uncached_keys[ckey] = len(uncached_badges)
                uncached_indices.append(len(resolved_pairs) - 1)
                uncached_badges.append((ba, bb))

        if uncached_badges:
            ddi_probs: np.ndarray
            sev_probs: np.ndarray
            model_used: str

            if mode == MODEL_MODE_HYBRID and self._xgb_model is not None and self._gatv2_model is not None:
                p_xgb, s_xgb = self._predict_xgb_batch(uncached_badges)
                p_gat, s_gat = self._predict_gnn_batch(
                    "gatv2",
                    self._gatv2_model,
                    self._gatv2_calibrator,
                    uncached_badges,
                    regime_calibrator=self._gatv2_regime_calibrator,
                )
                alpha = float(self._hybrid_scorer.alpha)
                ddi_probs, sev_probs, _ = self._hybrid_scorer.predict_risk(p_xgb, p_gat, s_xgb, s_gat)
                ddi_probs = ddi_probs.reshape(-1)
                model_used = f"{MODEL_MODE_HYBRID} (alpha={alpha:.2f})"
            elif mode in (MODEL_MODE_XGB, MODEL_MODE_HYBRID) and self._xgb_model is not None:
                ddi_probs, sev_probs = self._predict_xgb_batch(uncached_badges)
                model_used = (
                    MODEL_MODE_XGB
                    if mode == MODEL_MODE_XGB
                    else f"{MODEL_MODE_XGB} [Hybrid fallback]"
                )
            elif mode in (MODEL_MODE_GATV2, MODEL_MODE_HYBRID) and self._gatv2_model is not None:
                ddi_probs, sev_probs = self._predict_gnn_batch(
                    "gatv2",
                    self._gatv2_model,
                    self._gatv2_calibrator,
                    uncached_badges,
                    regime_calibrator=self._gatv2_regime_calibrator,
                )
                model_used = (
                    MODEL_MODE_GATV2
                    if mode == MODEL_MODE_GATV2
                    else f"{MODEL_MODE_GATV2} [Hybrid fallback]"
                )
            elif mode == MODEL_MODE_GIN and self._gin_model is not None:
                ddi_probs, sev_probs = self._predict_gnn_batch(
                    "gin",
                    self._gin_model,
                    self._gin_calibrator,
                    uncached_badges,
                    regime_calibrator=self._gin_regime_calibrator,
                )
                model_used = MODEL_MODE_GIN
            else:
                fb_ddi: list[float] = []
                fb_sev: list[tuple[float, float, float]] = []
                for ba, bb in uncached_badges:
                    p_val, s_val = self._predict_fallback_pair(ba, bb)
                    fb_ddi.append(p_val)
                    fb_sev.append(s_val)
                ddi_probs = np.asarray(fb_ddi, dtype=np.float64)
                sev_probs = np.asarray(fb_sev, dtype=np.float64)
                model_used = f"{mode} [Clinical Reference Fallback]"

            for idx, (ba, bb) in enumerate(uncached_badges):
                prob_val = float(np.clip(ddi_probs[idx], 0.0, 1.0))
                sev_tuple = _normalize_severity_tuple(sev_probs[idx])
                sev_label = SEVERITY_LABELS[int(np.argmax(sev_tuple))]
                risk_val = float(compute_risk_index(prob_val, np.asarray(sev_tuple, dtype=np.float64)))
                regime = _determine_regime_badge(ba.split, bb.split)
                db_known_sev = self._lookup_known_ddinter_severity(ba.drug_name, bb.drug_name)
                known_sev = db_known_sev
                contra = check_pair_clinical_contraindication(
                    ba.drug_name,
                    ba.atc_codes,
                    bb.drug_name,
                    bb.atc_codes,
                    smiles_a=ba.canonical_smiles,
                    smiles_b=bb.canonical_smiles,
                )
                clinical_mechanism = contra[1] if contra is not None else None
                rule_only_override = contra is not None and db_known_sev is None
                if rule_only_override:
                    known_sev = contra[0]

                min_tan = min(
                    self._get_nearest_train_tanimoto(ba),
                    self._get_nearest_train_tanimoto(bb),
                )
                ood_low_conf = False

                # Reconcile known clinical/rule severity with numeric risk score monotonically
                effective_clinical_sev = (
                    "Major"
                    if (known_sev == "Major" or (contra is not None and contra[0] == "Major"))
                    else known_sev
                )
                if effective_clinical_sev == "Major":
                    sev_label = "Major"
                    risk_val = max(risk_val, 0.60)
                elif effective_clinical_sev == "Moderate":
                    if sev_label != "Major":
                        sev_label = "Moderate"
                    risk_val = float(np.clip(max(risk_val, 0.35), 0.35, 0.58))
                elif effective_clinical_sev == "Minor":
                    if sev_label == "None":
                        sev_label = "Minor"
                else:
                    # Pure ML prediction (no DDInter or clinical rule hit):
                    # 1. Explicit Low/None tier for true negatives
                    if risk_val < 0.10 or prob_val < 0.15:
                        sev_label = "None"
                    # 2. OOD uncertainty dampening for Half-Cold (S1) / Cold (S2) with low similarity
                    elif regime in (REGIME_S1, REGIME_S2) and min_tan < 0.50:
                        ood_low_conf = True
                        reliability = float(np.clip(min_tan / 0.50, 0.0, 1.0))
                        dampen = 0.50 * (reliability**2)
                        prob_val = float(0.10 + (prob_val - 0.10) * dampen)
                        risk_val = float(
                            compute_risk_index(prob_val, np.asarray(sev_tuple, dtype=np.float64))
                        )
                        sev_label = "Low"

                if ood_low_conf:
                    short_reg = _regime_key(regime)
                    conf_tier = (
                        f"Low confidence ({short_reg} · nearest similarity {min_tan:.2f} "
                        "— insufficient evidence)"
                    )
                elif rule_only_override:
                    conf_tier = f"Clinical Rule Override ({effective_clinical_sev})"
                else:
                    conf_tier = _compute_confidence_tier(regime, known_sev)

                analysis = PairAnalysis(
                    drug_a=ba.drug_name,
                    drug_b=bb.drug_name,
                    regime_badge=regime,
                    ddi_prob=prob_val,
                    severity_probs=sev_tuple,
                    severity_label=sev_label,
                    risk_index=risk_val,
                    model_used=model_used,
                    known_ddinter_severity=known_sev,
                    min_train_tanimoto=min_tan,
                    confidence_tier=conf_tier,
                    clinical_mechanism=clinical_mechanism,
                    ood_low_confidence=ood_low_conf,
                )
                ckey = (ba.drug_name.lower(), bb.drug_name.lower(), mode)
                self._pair_cache[ckey] = analysis

        return [self._pair_cache[ckey] for _, _, ckey in resolved_pairs]

    def score_pair(
        self,
        drug_a: str,
        drug_b: str,
        model_mode: str = MODEL_MODE_HYBRID,
    ) -> PairAnalysis:
        """Score a single unordered Drug Pair with strict order invariance f(A, B) == f(B, A)."""
        return self._score_pairs_batch([(drug_a, drug_b)], model_mode=model_mode)[0]

    def _validate_regimen(self, drugs: list[str]) -> list[DrugRegimeBadge]:
        """Validate 2-5 distinct catalog/registered drugs and return canonically sorted badges."""
        if not isinstance(drugs, (list, tuple)):
            raise ValueError("Regimen drugs must be provided as a list of 2 to 5 drug names.")
        seen: dict[str, DrugRegimeBadge] = {}
        for raw_name in drugs:
            badge = self.get_drug_badge(str(raw_name))
            seen.setdefault(badge.drug_name.lower(), badge)

        if len(seen) < 2 or len(seen) > 5:
            raise ValueError(
                f"A medication Regimen must contain 2 to 5 distinct drugs, got {len(seen)}."
            )
        return [seen[k] for k in sorted(seen.keys())]

    def _pair_analysis_to_risk_prediction(self, analysis: PairAnalysis) -> PairRiskPrediction:
        """Convert a PairAnalysis into the recommender module's PairRiskPrediction contract."""
        return PairRiskPrediction(
            drug_a=analysis.drug_a,
            drug_b=analysis.drug_b,
            ddi_prob=analysis.ddi_prob,
            severity_probs=analysis.severity_probs,
            severity_label=analysis.severity_label,
            risk_index=analysis.risk_index,
        )

    def screen_regimen(
        self,
        drugs: list[str],
        model_mode: str = MODEL_MODE_HYBRID,
        compute_recommendations: bool = True,
    ) -> RegimenScreeningResult:
        """Screen a 2-5 drug regimen for pairwise DDIs, ATC/LASA guardrails, and safer swaps."""
        t0 = time.perf_counter()
        mode = self._validate_model_mode(model_mode)
        badges = self._validate_regimen(drugs)
        ordered_drugs = [badge.drug_name for badge in badges]

        # 1. Score all C(n, 2) unordered pairs in one vectorized batch.
        regimen_pairs = [
            (ordered_drugs[i], ordered_drugs[j])
            for i in range(len(ordered_drugs))
            for j in range(i + 1, len(ordered_drugs))
        ]
        pair_analyses = self._score_pairs_batch(regimen_pairs, model_mode=mode)
        pair_analyses.sort(
            key=lambda p: (-round(p.risk_index, 9), p.drug_a.lower(), p.drug_b.lower())
        )

        # 2. Run deterministic ATC duplicate-therapy and ISMP LASA guardrails.
        regimen_atc = {badge.drug_name: list(badge.atc_codes) for badge in badges}
        guardrails = analyze_regimen_guardrails(
            drugs=ordered_drugs,
            atc_lookup=regimen_atc,
            class_descriptions=self._atc_descriptions,
        )

        # 3. Recommend safer ATC substitutes for Major DDI or ATC Duplicate offending drugs.
        recommendations: dict[str, list[AlternativeRecommendation]] = {}
        if compute_recommendations:
            offending: set[str] = set()
            for pair in pair_analyses:
                is_major_ml = (
                    pair.severity_label == "Major"
                    and pair.risk_index >= MAJOR_RECOMMENDATION_RISK_THRESHOLD
                )
                is_major_ref = pair.known_ddinter_severity == "Major"
                if is_major_ml or is_major_ref:
                    offending.add(pair.drug_a)
                    offending.add(pair.drug_b)
            for dup in guardrails.atc_duplicates:
                offending.add(dup.drug_a)
                offending.add(dup.drug_b)

            if offending:
                max_candidates = 20
                # Pre-warm pair cache in one vectorized batch across all ATC substitute candidates.
                batch_pairs_to_warm: list[tuple[str, str]] = []
                for target in sorted(offending, key=lambda d: (d.lower(), d)):
                    candidates = find_atc_candidates(
                        target_drug=target,
                        catalog_atc=self._catalog_atc,
                        exclude_drugs=set(ordered_drugs),
                        max_candidates=max_candidates,
                    )
                    partners = [d for d in ordered_drugs if d.lower() != target.lower()]
                    for cand_drug, _, _, _ in candidates:
                        for partner in partners:
                            batch_pairs_to_warm.append((partner, cand_drug))

                if batch_pairs_to_warm:
                    self._score_pairs_batch(batch_pairs_to_warm, model_mode=mode)

                def _cached_pair_scorer(drug_u: str, drug_v: str) -> PairRiskPrediction:
                    return self._pair_analysis_to_risk_prediction(
                        self.score_pair(drug_u, drug_v, model_mode=mode)
                    )

                for target in sorted(offending, key=lambda d: (d.lower(), d)):
                    recs = recommend_safer_alternatives(
                        regimen=ordered_drugs,
                        target_drug=target,
                        pair_scorer=_cached_pair_scorer,
                        catalog_atc=self._catalog_atc,
                        top_k=3,
                        max_candidates=max_candidates,
                    )
                    if recs:
                        recommendations[target] = recs

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return RegimenScreeningResult(
            drugs=ordered_drugs,
            drug_badges=badges,
            pair_analyses=pair_analyses,
            guardrails=guardrails,
            recommendations=recommendations,
            latency_ms=float(latency_ms),
        )

    def explain_pair(
        self,
        drug_a: str,
        drug_b: str,
        method: str = "shap",
    ) -> PairExplanation:
        """Generate RDKit 2D substructure highlight SVGs via TreeSHAP, GATv2 attention, or fallback."""
        req_method = method.strip().lower()
        if req_method not in {"shap", "gatv2", "auto"}:
            raise ValueError(f"Unsupported explanation method {method!r}; expected 'shap', 'gatv2', or 'auto'.")

        badge_a = self.get_drug_badge(drug_a)
        badge_b = self.get_drug_badge(drug_b)
        if badge_a.drug_name.lower() == badge_b.drug_name.lower():
            raise ValueError("Cannot explain a drug paired with itself.")

        # Resolve active explanation backend transparently.
        if req_method == "auto":
            if self._xgb_model is not None and self._xgb_model.binary_model is not None:
                effective = "shap"
            elif self._gatv2_model is not None:
                effective = "gatv2"
            else:
                effective = "fallback"
        elif req_method == "shap":
            effective = (
                "shap"
                if (self._xgb_model is not None and self._xgb_model.binary_model is not None)
                else "fallback"
            )
        else:
            effective = "gatv2" if self._gatv2_model is not None else "fallback"

        cache_key = (badge_a.drug_name.lower(), badge_b.drug_name.lower(), effective)
        cached = self._explanation_cache.get(cache_key)
        if cached is not None:
            return cached

        # Check swapped cache entry to stay strictly order-invariant and halve work.
        swapped_key = (badge_b.drug_name.lower(), badge_a.drug_name.lower(), effective)
        cached_swapped = self._explanation_cache.get(swapped_key)
        if cached_swapped is not None:
            swapped_result = PairExplanation(
                drug_a=cached_swapped.drug_b,
                drug_b=cached_swapped.drug_a,
                method=cached_swapped.method,
            )
            self._explanation_cache[cache_key] = swapped_result
            return swapped_result

        if effective == "shap":
            assert self._xgb_model is not None and self._xgb_model.binary_model is not None
            pair_vec = self._build_xgb_pair_vector(badge_a, badge_b)
            explanation = explain_pair_shap(
                xgb_model=self._xgb_model.binary_model,
                drug_a_name=badge_a.drug_name,
                smiles_a=badge_a.canonical_smiles,
                drug_b_name=badge_b.drug_name,
                smiles_b=badge_b.canonical_smiles,
                pair_vec=pair_vec,
            )
        elif effective == "gatv2":
            assert self._gatv2_model is not None
            gnn_out = self._gatv2_model.predict_pair_smiles(
                badge_a.canonical_smiles,
                badge_b.canonical_smiles,
                device="cpu",
                return_attention=True,
            )
            explanation = explain_pair_gnn_attention(
                drug_a_name=badge_a.drug_name,
                smiles_a=badge_a.canonical_smiles,
                atom_scores_a=gnn_out["atom_scores_a"],
                drug_b_name=badge_b.drug_name,
                smiles_b=badge_b.canonical_smiles,
                atom_scores_b=gnn_out["atom_scores_b"],
            )
        else:
            explanation = render_pair_explanation_svgs(
                drug_a_name=badge_a.drug_name,
                smiles_a=badge_a.canonical_smiles,
                drug_b_name=badge_b.drug_name,
                smiles_b=badge_b.canonical_smiles,
            )

        self._explanation_cache[cache_key] = explanation
        return explanation

    def simulate_swap(
        self,
        drugs: list[str],
        original_drug: str,
        replacement_drug: str,
        model_mode: str = MODEL_MODE_HYBRID,
    ) -> tuple[RegimenScreeningResult, RegimenScreeningResult]:
        """Preview full-regimen safety before and after replacing one drug with a substitute."""
        before_badges = self._validate_regimen(drugs)
        orig_badge = self.get_drug_badge(original_drug)
        repl_badge = self.get_drug_badge(replacement_drug)

        orig_key = orig_badge.drug_name.lower()
        if all(b.drug_name.lower() != orig_key for b in before_badges):
            raise ValueError(f"Original drug {original_drug!r} is not present in regimen {drugs!r}.")

        before_drugs = [b.drug_name for b in before_badges]
        after_drugs = [
            repl_badge.drug_name if b.drug_name.lower() == orig_key else b.drug_name
            for b in before_badges
        ]

        before_result = self.screen_regimen(
            before_drugs,
            model_mode=model_mode,
            compute_recommendations=False,
        )
        after_result = self.screen_regimen(
            after_drugs,
            model_mode=model_mode,
            compute_recommendations=False,
        )
        return (before_result, after_result)
