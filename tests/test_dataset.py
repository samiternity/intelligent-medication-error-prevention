"""Tests for data catalog, cold-start S0/S1/S2 splitting, and PU negative sampling."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import requests
from rdkit import Chem

from src.catalog import (
    BUILTIN_CLINICAL_DRUGS,
    build_drug_catalog,
    load_atc_class_descriptions,
    load_ddinter_csvs,
    load_who_atc_csv,
    normalize_drug_name,
    resolve_smiles_pubchem,
)
from src.dataset import (
    ColdSplitBundle,
    assemble_split_dataset,
    build_cold_splits,
    canonicalize_pair,
    load_splits,
    sample_negatives,
    save_splits,
)


def _make_synthetic_ddi_graph(n_drugs: int = 40, seed: int = 42) -> pd.DataFrame:
    """Create a deterministic skewed synthetic DDI graph with hub and peripheral drugs."""
    rng = np.random.default_rng(seed)
    drugs = [f"Drug_{i:03d}" for i in range(n_drugs)]
    hubs = drugs[:6]
    periphery = drugs[6:]

    pairs: set[tuple[str, str]] = set()
    # Give hub drugs high interaction degree across all drugs.
    for hub in hubs:
        partners = rng.choice(drugs, size=min(22, n_drugs - 1), replace=False)
        for partner in partners:
            if hub != partner:
                pairs.add(canonicalize_pair(hub, str(partner)))

    # Give peripheral drugs sparse random interactions.
    for drug in periphery:
        partners = rng.choice(periphery, size=3, replace=False)
        for partner in partners:
            if drug != partner:
                pairs.add(canonicalize_pair(drug, str(partner)))

    severities = ["Minor", "Moderate", "Major"]
    rows = []
    for idx, (drug_a, drug_b) in enumerate(sorted(pairs)):
        sev_idx = idx % 3
        rows.append(
            {
                "drug_a": drug_a,
                "drug_b": drug_b,
                "ddinter_id_a": f"DDInter{drug_a.split('_')[1]}",
                "ddinter_id_b": f"DDInter{drug_b.split('_')[1]}",
                "severity_label": severities[sev_idx],
                "severity_idx": sev_idx,
            }
        )
    return pd.DataFrame(rows)


class TestCatalog:
    """Tests for src/catalog.py public interfaces."""

    def test_normalize_drug_name_strips_salts_and_whitespace(self) -> None:
        assert normalize_drug_name("  Warfarin Sodium ") == "warfarin"
        assert normalize_drug_name("Metoprolol Tartrate") == "metoprolol"
        assert normalize_drug_name("Amlodipine   besylate") == "amlodipine"
        assert normalize_drug_name("Metformin Hydrochloride") == "metformin"
        assert normalize_drug_name("Diclofenac potassium") == "diclofenac"
        assert normalize_drug_name("Atorvastatin Calcium") == "atorvastatin"
        assert normalize_drug_name("DrugX sodium phosphate") == "drugx"
        # Do not erase a drug whose entire name is a salt token.
        assert normalize_drug_name("Calcium") == "calcium"
        assert normalize_drug_name("Potassium chloride") == "potassium"
        assert normalize_drug_name("") == ""

    def test_load_ddinter_csvs_canonicalizes_deduplicates_and_logs_drops(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        csv_a = tmp_path / "ddinter_downloads_code_A.csv"
        csv_b = tmp_path / "ddinter_downloads_code_B.csv"

        pd.DataFrame(
            [
                # Reversed order: should canonicalize to (Aspirin, Warfarin) and swap IDs
                {
                    "DDInterID_A": "DDInter10",
                    "Drug_A": "Warfarin",
                    "DDInterID_B": "DDInter01",
                    "Drug_B": "Aspirin",
                    "Level": "Moderate",
                },
                # Self-loop: should be dropped
                {
                    "DDInterID_A": "DDInter10",
                    "Drug_A": "Warfarin",
                    "DDInterID_B": "DDInter10",
                    "Drug_B": "Warfarin",
                    "Level": "Major",
                },
                # Unknown severity: should be dropped
                {
                    "DDInterID_A": "DDInter02",
                    "Drug_A": "Metformin",
                    "DDInterID_B": "DDInter03",
                    "Drug_B": "Lisinopril",
                    "Level": "Unknown",
                },
            ]
        ).to_csv(csv_a, index=False)

        pd.DataFrame(
            [
                # Duplicate pair with higher severity (Major > Moderate): must win
                {
                    "DDInterID_A": "DDInter01",
                    "Drug_A": "Aspirin",
                    "DDInterID_B": "DDInter10",
                    "Drug_B": "Warfarin",
                    "Level": "Major",
                },
                {
                    "DDInterID_A": "DDInter04",
                    "Drug_A": "Sildenafil",
                    "DDInterID_B": "DDInter05",
                    "Drug_B": "Nitroglycerin",
                    "Level": "Minor",
                },
            ]
        ).to_csv(csv_b, index=False)

        with caplog.at_level(logging.INFO):
            df = load_ddinter_csvs(tmp_path)

        assert list(df.columns) == [
            "drug_a",
            "drug_b",
            "ddinter_id_a",
            "ddinter_id_b",
            "severity_label",
            "severity_idx",
        ]
        assert len(df) == 2

        pair_row = df[(df["drug_a"] == "Aspirin") & (df["drug_b"] == "Warfarin")].iloc[0]
        assert pair_row["ddinter_id_a"] == "DDInter01"
        assert pair_row["ddinter_id_b"] == "DDInter10"
        assert pair_row["severity_label"] == "Major"
        assert pair_row["severity_idx"] == 2

        nitrate_row = df[(df["drug_a"] == "Nitroglycerin") & (df["drug_b"] == "Sildenafil")].iloc[0]
        assert nitrate_row["ddinter_id_a"] == "DDInter05"
        assert nitrate_row["ddinter_id_b"] == "DDInter04"
        assert nitrate_row["severity_idx"] == 0

        # Dropped counts must be logged.
        assert any("dropped" in record.message.lower() for record in caplog.records)

    def test_load_ddinter_csvs_raises_when_missing(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_ddinter_csvs(tmp_path)

    def test_load_who_atc_csv_and_class_descriptions(self, tmp_path: Path) -> None:
        atc_csv = tmp_path / "WHO ATC-DDD 2024-07-31.csv"
        pd.DataFrame(
            [
                {"atc_code": "B", "atc_name": "BLOOD AND BLOOD FORMING ORGANS"},
                {"atc_code": "B01", "atc_name": "ANTITHROMBOTIC AGENTS"},
                {"atc_code": "B01A", "atc_name": "ANTITHROMBOTIC AGENTS"},
                {"atc_code": "B01AA", "atc_name": "Vitamin K antagonists"},
                {"atc_code": "B01AA03", "atc_name": "warfarin"},
                {"atc_code": "B01AC06", "atc_name": "acetylsalicylic acid"},
                {"atc_code": "N02BA01", "atc_name": "acetylsalicylic acid"},
                {"atc_code": "N02BA01", "atc_name": "Acetylsalicylic acid"},
            ]
        ).to_csv(atc_csv, index=False)

        atc_map = load_who_atc_csv(atc_csv)
        assert atc_map["warfarin"] == ["B01AA03"]
        assert atc_map["acetylsalicylic acid"] == ["B01AC06", "N02BA01"]
        assert "vitamin k antagonists" not in atc_map

        descriptions = load_atc_class_descriptions(atc_csv)
        assert descriptions["B01"] == "ANTITHROMBOTIC AGENTS"
        assert descriptions["B01A"] == "ANTITHROMBOTIC AGENTS"
        assert descriptions["B01AA"] == "Vitamin K antagonists"
        assert "B" not in descriptions
        assert "B01AA03" not in descriptions

    def test_resolve_smiles_pubchem_caches_canonicalizes_and_survives_errors(
        self, tmp_path: Path
    ) -> None:
        cache_file = tmp_path / "smiles_cache.json"

        def _fake_get(url: str, timeout: float = 10.0) -> MagicMock:
            resp = MagicMock()
            if "Aspirin" in url or "aspirin" in url:
                resp.status_code = 200
                # Non-canonical aspirin SMILES to prove RDKit canonicalization runs
                resp.json.return_value = {
                    "PropertyTable": {"Properties": [{"CanonicalSMILES": "O=C(O)c1ccccc1OC(=O)C"}]}
                }
                return resp
            if "BadSmilesDrug" in url:
                resp.status_code = 200
                resp.json.return_value = {
                    "PropertyTable": {"Properties": [{"CanonicalSMILES": "NOT_A_VALID_SMILES"}]}
                }
                return resp
            raise requests.ConnectionError("Simulated network outage")

        with patch("src.catalog.requests.get", side_effect=_fake_get) as mock_get:
            resolved = resolve_smiles_pubchem(
                ["Aspirin", "BadSmilesDrug", "UnreachableDrug"],
                cache_path=cache_file,
                timeout=2.0,
            )
            assert "Aspirin" in resolved
            assert resolved["Aspirin"] == Chem.MolToSmiles(
                Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O"), canonical=True
            )
            assert "BadSmilesDrug" not in resolved
            assert "UnreachableDrug" not in resolved
            assert cache_file.exists()
            call_count_first = mock_get.call_count

        # Second call for Aspirin must use the disk cache and avoid network calls.
        with patch("src.catalog.requests.get") as mock_get_second:
            cached_resolved = resolve_smiles_pubchem(["Aspirin"], cache_path=cache_file)
            assert cached_resolved["Aspirin"] == resolved["Aspirin"]
            assert mock_get_second.call_count == 0
            assert call_count_first >= 1

    def test_builtin_clinical_drugs_and_build_drug_catalog(self) -> None:
        expected_presets = {
            "Warfarin",
            "Aspirin",
            "Acetaminophen",
            "Sildenafil",
            "Nitroglycerin",
            "Ibuprofen",
            "Naproxen",
            "Celecoxib",
            "Meloxicam",
            "Diclofenac",
            "Hydralazine",
            "Hydroxyzine",
            "Clopidogrel",
            "Omeprazole",
            "Pantoprazole",
            "Simvastatin",
            "Atorvastatin",
            "Pravastatin",
            "Rosuvastatin",
            "Amiodarone",
            "Metformin",
            "Lisinopril",
            "Amlodipine",
            "Metoprolol",
        }
        assert expected_presets.issubset(set(BUILTIN_CLINICAL_DRUGS.keys()))
        for name in expected_presets:
            meta = BUILTIN_CLINICAL_DRUGS[name]
            mol = Chem.MolFromSmiles(meta["smiles"])
            assert mol is not None, f"Invalid SMILES for {name}"
            assert Chem.MolToSmiles(mol, canonical=True) == meta["smiles"]
            assert len(meta["atc_codes"]) >= 1
            assert all(len(code) == 7 for code in meta["atc_codes"])

        ddi_df = pd.DataFrame(
            [
                {
                    "drug_a": "Aspirin",
                    "drug_b": "Warfarin sodium",
                    "ddinter_id_a": "DDInter1",
                    "ddinter_id_b": "DDInter2",
                    "severity_label": "Major",
                    "severity_idx": 2,
                },
                {
                    "drug_a": "Aspirin",
                    "drug_b": "Ibuprofen",
                    "ddinter_id_a": "DDInter1",
                    "ddinter_id_b": "DDInter3",
                    "severity_label": "Moderate",
                    "severity_idx": 1,
                },
            ]
        )

        # Even with empty smiles_map and atc_map, fallback guarantees preset coverage.
        catalog = build_drug_catalog(ddi_df, smiles_map={}, atc_map={})
        assert list(catalog.columns) == [
            "drug_name",
            "normalized_name",
            "ddinter_id",
            "smiles",
            "atc_codes",
            "atc_l3",
            "atc_l4",
            "degree",
        ]
        assert len(catalog) == 3

        aspirin = catalog[catalog["drug_name"] == "Aspirin"].iloc[0]
        assert aspirin["normalized_name"] == "aspirin"
        assert aspirin["ddinter_id"] == "DDInter1"
        assert aspirin["atc_codes"] == "B01AC06|N02BA01"
        assert aspirin["atc_l3"] == "B01A|N02B"
        assert aspirin["atc_l4"] == "B01AC|N02BA"
        assert aspirin["degree"] == 2
        assert Chem.MolFromSmiles(aspirin["smiles"]) is not None

        warfarin = catalog[catalog["drug_name"] == "Warfarin sodium"].iloc[0]
        assert warfarin["normalized_name"] == "warfarin"
        assert warfarin["atc_codes"] == "B01AA03"
        assert warfarin["atc_l4"] == "B01AA"
        assert warfarin["degree"] == 1
        assert Chem.MolFromSmiles(warfarin["smiles"]) is not None


class TestColdSplitsAndNegatives:
    """Tests for src/dataset.py cold-split invariants, leakage guards, and PU sampling."""

    def test_canonicalize_pair_order_invariance(self) -> None:
        assert canonicalize_pair("Warfarin", "Aspirin") == ("Aspirin", "Warfarin")
        assert canonicalize_pair("Aspirin", "Warfarin") == ("Aspirin", "Warfarin")

    def test_cold_splits_disjoint_partitions_and_regime_invariants(self) -> None:
        ddi_df = _make_synthetic_ddi_graph(n_drugs=40, seed=42)
        bundle = build_cold_splits(ddi_df, seed=42)

        assert isinstance(bundle, ColdSplitBundle)

        # 1. Disjoint drug partitions covering every unique drug.
        assert bundle.train_drugs.isdisjoint(bundle.val_drugs)
        assert bundle.train_drugs.isdisjoint(bundle.test_drugs)
        assert bundle.val_drugs.isdisjoint(bundle.test_drugs)

        all_input_drugs = set(ddi_df["drug_a"]).union(set(ddi_df["drug_b"]))
        assert bundle.train_drugs | bundle.val_drugs | bundle.test_drugs == all_input_drugs
        assert len(bundle.train_drugs) == 28  # 70% of 40
        assert len(bundle.val_drugs) == 6  # 15% of 40
        assert len(bundle.test_drugs) == 6  # 15% of 40

        # 2. train_pos and s0_pos: both endpoints strictly in D_train, zero overlap.
        train_pairs = set(zip(bundle.train_pos["drug_a"], bundle.train_pos["drug_b"]))
        s0_pairs = set(zip(bundle.s0_pos["drug_a"], bundle.s0_pos["drug_b"]))
        assert len(train_pairs) > 0
        assert len(s0_pairs) > 0
        assert train_pairs.isdisjoint(s0_pairs)
        for a, b in train_pairs | s0_pairs:
            assert a in bundle.train_drugs and b in bundle.train_drugs

        # 3. val_pos: involves D_val and (D_train or D_val), strictly zero D_test drugs.
        assert len(bundle.val_pos) > 0
        for a, b in zip(bundle.val_pos["drug_a"], bundle.val_pos["drug_b"]):
            assert a not in bundle.test_drugs and b not in bundle.test_drugs
            assert (a in bundle.val_drugs) or (b in bundle.val_drugs)
            assert a in (bundle.train_drugs | bundle.val_drugs)
            assert b in (bundle.train_drugs | bundle.val_drugs)

        # 4. s1_pos: strictly one drug in D_train and one drug in D_test.
        assert len(bundle.s1_pos) > 0
        for a, b in zip(bundle.s1_pos["drug_a"], bundle.s1_pos["drug_b"]):
            in_train = (a in bundle.train_drugs) + (b in bundle.train_drugs)
            in_test = (a in bundle.test_drugs) + (b in bundle.test_drugs)
            assert in_train == 1 and in_test == 1

        # 5. s2_pos: strictly both drugs in D_test.
        assert len(bundle.s2_pos) > 0
        for a, b in zip(bundle.s2_pos["drug_a"], bundle.s2_pos["drug_b"]):
            assert a in bundle.test_drugs and b in bundle.test_drugs

    def test_train_degrees_strictly_from_train_pos_only(self) -> None:
        ddi_df = _make_synthetic_ddi_graph(n_drugs=40, seed=42)
        bundle = build_cold_splits(ddi_df, seed=42)

        # Zero val or test drugs may appear in train_degrees.
        assert set(bundle.train_degrees.keys()) == bundle.train_drugs
        assert set(bundle.train_degrees.keys()).isdisjoint(bundle.val_drugs)
        assert set(bundle.train_degrees.keys()).isdisjoint(bundle.test_drugs)

        # Exact match against degrees computed exclusively from train_pos.
        expected_degrees = {drug: 0 for drug in bundle.train_drugs}
        for a, b in zip(bundle.train_pos["drug_a"], bundle.train_pos["drug_b"]):
            expected_degrees[a] += 1
            expected_degrees[b] += 1

        assert bundle.train_degrees == expected_degrees
        assert sum(bundle.train_degrees.values()) == 2 * len(bundle.train_pos)

        # Verify at least one train drug participates in held-out splits (s0/val/s1)
        # and confirm those held-out edges did NOT leak into train_degrees.
        held_out_total_degree = 0
        for split_df in (bundle.s0_pos, bundle.val_pos, bundle.s1_pos):
            for a, b in zip(split_df["drug_a"], split_df["drug_b"]):
                if a in bundle.train_drugs:
                    held_out_total_degree += 1
                if b in bundle.train_drugs:
                    held_out_total_degree += 1
        assert held_out_total_degree > 0

    def test_cold_splits_reproducible_across_input_row_shuffling(self) -> None:
        ddi_df = _make_synthetic_ddi_graph(n_drugs=40, seed=42)
        shuffled_df = ddi_df.sample(frac=1.0, random_state=999).reset_index(drop=True)

        bundle_a = build_cold_splits(ddi_df, seed=42)
        bundle_b = build_cold_splits(shuffled_df, seed=42)

        assert bundle_a.train_drugs == bundle_b.train_drugs
        assert bundle_a.val_drugs == bundle_b.val_drugs
        assert bundle_a.test_drugs == bundle_b.test_drugs
        assert bundle_a.train_degrees == bundle_b.train_degrees
        pd.testing.assert_frame_equal(bundle_a.train_pos, bundle_b.train_pos)
        pd.testing.assert_frame_equal(bundle_a.val_pos, bundle_b.val_pos)
        pd.testing.assert_frame_equal(bundle_a.s0_pos, bundle_b.s0_pos)
        pd.testing.assert_frame_equal(bundle_a.s1_pos, bundle_b.s1_pos)
        pd.testing.assert_frame_equal(bundle_a.s2_pos, bundle_b.s2_pos)

    @pytest.mark.parametrize("strategy", ["uniform", "degree_matched"])
    @pytest.mark.parametrize("ratio", [1, 3])
    def test_sample_negatives_invariants_and_ratios(self, strategy: str, ratio: int) -> None:
        ddi_df = _make_synthetic_ddi_graph(n_drugs=50, seed=42)
        bundle = build_cold_splits(ddi_df, seed=42)

        # Deliberately include non-canonical tuples in known_positive_pairs to test robustness.
        all_pos_pairs = {
            (b, a) if idx % 2 == 0 else (a, b)
            for idx, (a, b) in enumerate(zip(ddi_df["drug_a"], ddi_df["drug_b"]))
        }
        canonical_all_pos = {canonicalize_pair(a, b) for a, b in all_pos_pairs}

        train_pool = sorted(bundle.train_drugs)
        neg_df = sample_negatives(
            pos_df=bundle.s0_pos,
            allowed_drugs_a=train_pool,
            allowed_drugs_b=train_pool,
            known_positive_pairs=all_pos_pairs,
            ratio=ratio,
            strategy=strategy,
            drug_degrees=bundle.train_degrees,
            seed=42,
        )

        assert len(neg_df) == len(bundle.s0_pos) * ratio
        assert list(neg_df.columns) == ["drug_a", "drug_b", "label", "severity_idx"]
        assert (neg_df["label"] == 0).all()
        assert (neg_df["severity_idx"] == -1).all()

        sampled_pairs = list(zip(neg_df["drug_a"], neg_df["drug_b"]))
        # Zero duplicates, zero self-loops, canonical ordering, zero positive leakage.
        assert len(sampled_pairs) == len(set(sampled_pairs))
        for a, b in sampled_pairs:
            assert a < b
            assert a in bundle.train_drugs and b in bundle.train_drugs
            assert (a, b) not in canonical_all_pos

    def test_sample_negatives_s1_cross_pool_invariants(self) -> None:
        ddi_df = _make_synthetic_ddi_graph(n_drugs=50, seed=42)
        bundle = build_cold_splits(ddi_df, seed=42)
        canonical_all_pos = set(zip(ddi_df["drug_a"], ddi_df["drug_b"]))

        neg_s1 = sample_negatives(
            pos_df=bundle.s1_pos,
            allowed_drugs_a=sorted(bundle.train_drugs),
            allowed_drugs_b=sorted(bundle.test_drugs),
            known_positive_pairs=canonical_all_pos,
            ratio=1,
            strategy="degree_matched",
            drug_degrees=bundle.train_degrees,
            seed=42,
        )

        assert len(neg_s1) == len(bundle.s1_pos)
        for a, b in zip(neg_s1["drug_a"], neg_s1["drug_b"]):
            assert a < b
            assert (a, b) not in canonical_all_pos
            in_train = (a in bundle.train_drugs) + (b in bundle.train_drugs)
            in_test = (a in bundle.test_drugs) + (b in bundle.test_drugs)
            assert in_train == 1 and in_test == 1

    def test_degree_matched_negatives_track_positive_degree_distribution(self) -> None:
        # Build a strongly skewed graph (4 hubs + 60 peripheral drugs) so hub bias is unmistakable.
        rng = np.random.default_rng(42)
        n_drugs = 64
        drugs = [f"D_{i:03d}" for i in range(n_drugs)]
        hubs = drugs[:4]
        periphery = drugs[4:]

        pairs: set[tuple[str, str]] = set()
        for hub in hubs:
            for p in rng.choice(periphery, size=28, replace=False):
                pairs.add(canonicalize_pair(hub, str(p)))
        for p in periphery:
            partner = str(rng.choice(periphery))
            if partner != p:
                pairs.add(canonicalize_pair(p, partner))

        pos_df = pd.DataFrame(
            [{"drug_a": a, "drug_b": b, "severity_idx": 1} for a, b in sorted(pairs)]
        )
        degrees = {d: 0 for d in drugs}
        for a, b in pairs:
            degrees[a] += 1
            degrees[b] += 1

        unif_neg = sample_negatives(
            pos_df=pos_df,
            allowed_drugs_a=drugs,
            allowed_drugs_b=drugs,
            known_positive_pairs=pairs,
            ratio=1,
            strategy="uniform",
            drug_degrees=degrees,
            seed=42,
        )
        deg_neg = sample_negatives(
            pos_df=pos_df,
            allowed_drugs_a=drugs,
            allowed_drugs_b=drugs,
            known_positive_pairs=pairs,
            ratio=1,
            strategy="degree_matched",
            drug_degrees=degrees,
            seed=42,
        )

        def _mean_endpoint_degree(df: pd.DataFrame) -> float:
            vals = [degrees[a] for a in df["drug_a"]] + [degrees[b] for b in df["drug_b"]]
            return float(np.mean(vals))

        pos_mean = _mean_endpoint_degree(pos_df)
        unif_mean = _mean_endpoint_degree(unif_neg)
        deg_mean = _mean_endpoint_degree(deg_neg)

        # Degree-matched mean endpoint degree must be much closer to positives than uniform.
        assert abs(deg_mean - pos_mean) < abs(unif_mean - pos_mean)

        # Node appearance frequency correlation with positives must be higher for degree-matched.
        def _freq_vector(df: pd.DataFrame) -> np.ndarray:
            counts = {d: 0 for d in drugs}
            for a, b in zip(df["drug_a"], df["drug_b"]):
                counts[a] += 1
                counts[b] += 1
            return np.array([counts[d] for d in drugs], dtype=float)

        pos_freq = _freq_vector(pos_df)
        unif_corr = float(np.corrcoef(pos_freq, _freq_vector(unif_neg))[0, 1])
        deg_corr = float(np.corrcoef(pos_freq, _freq_vector(deg_neg))[0, 1])
        assert deg_corr > unif_corr + 0.3
        assert deg_corr > 0.7

    def test_sample_negatives_and_assemble_deterministic_with_seed_42(self) -> None:
        ddi_df = _make_synthetic_ddi_graph(n_drugs=40, seed=42)
        bundle = build_cold_splits(ddi_df, seed=42)
        known_pos = set(zip(ddi_df["drug_a"], ddi_df["drug_b"]))
        pool = sorted(bundle.train_drugs)

        neg_1 = sample_negatives(
            bundle.train_pos,
            pool,
            pool,
            known_pos,
            ratio=1,
            strategy="degree_matched",
            drug_degrees=bundle.train_degrees,
            seed=42,
        )
        neg_2 = sample_negatives(
            bundle.train_pos,
            pool,
            pool,
            known_pos,
            ratio=1,
            strategy="degree_matched",
            drug_degrees=bundle.train_degrees,
            seed=42,
        )
        pd.testing.assert_frame_equal(neg_1, neg_2)

        assembled_1 = assemble_split_dataset(bundle.train_pos, neg_1)
        assembled_2 = assemble_split_dataset(bundle.train_pos, neg_2)
        pd.testing.assert_frame_equal(assembled_1, assembled_2)

        assert len(assembled_1) == len(bundle.train_pos) + len(neg_1)
        assert (assembled_1["label"] == 1).sum() == len(bundle.train_pos)
        assert (assembled_1["label"] == 0).sum() == len(neg_1)
        assert (assembled_1.loc[assembled_1["label"] == 0, "severity_idx"] == -1).all()
        assert (assembled_1.loc[assembled_1["label"] == 1, "severity_idx"] >= 0).all()

    def test_save_and_load_splits_roundtrip(self, tmp_path: Path) -> None:
        ddi_df = _make_synthetic_ddi_graph(n_drugs=40, seed=42)
        bundle = build_cold_splits(ddi_df, seed=42)

        out_dir = tmp_path / "splits"
        save_splits(bundle, out_dir)
        loaded = load_splits(out_dir)

        assert loaded.train_drugs == bundle.train_drugs
        assert loaded.val_drugs == bundle.val_drugs
        assert loaded.test_drugs == bundle.test_drugs
        assert loaded.train_degrees == bundle.train_degrees
        pd.testing.assert_frame_equal(loaded.train_pos, bundle.train_pos)
        pd.testing.assert_frame_equal(loaded.val_pos, bundle.val_pos)
        pd.testing.assert_frame_equal(loaded.s0_pos, bundle.s0_pos)
        pd.testing.assert_frame_equal(loaded.s1_pos, bundle.s1_pos)
        pd.testing.assert_frame_equal(loaded.s2_pos, bundle.s2_pos)

    def test_sample_negatives_edge_cases_and_validation(self) -> None:
        empty_pos = pd.DataFrame(columns=["drug_a", "drug_b", "severity_idx"])
        neg_empty = sample_negatives(
            empty_pos,
            allowed_drugs_a=["A", "B"],
            allowed_drugs_b=["A", "B"],
            known_positive_pairs=set(),
            ratio=1,
            strategy="uniform",
            seed=42,
        )
        assert len(neg_empty) == 0
        assert list(neg_empty.columns) == ["drug_a", "drug_b", "label", "severity_idx"]

        with pytest.raises(ValueError, match="Unsupported sampling strategy"):
            sample_negatives(
                empty_pos,
                allowed_drugs_a=["A", "B"],
                allowed_drugs_b=["A", "B"],
                known_positive_pairs=set(),
                strategy="invalid_mode",
            )

        with pytest.raises(ValueError, match="ratio must be >= 1"):
            sample_negatives(
                empty_pos,
                allowed_drugs_a=["A", "B"],
                allowed_drugs_b=["A", "B"],
                known_positive_pairs=set(),
                ratio=0,
            )

