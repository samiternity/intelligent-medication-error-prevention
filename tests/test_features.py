"""Tests for symmetric ECFP4 molecular features, descriptors, and PyG graphs."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from rdkit import Chem

from src.features import (
    ATC_LEVEL1_LETTERS,
    ATC_PAIR_FEATURE_DIM,
    ATOM_FEATURE_DIM,
    BOND_FEATURE_DIM,
    CHEMBERTA_PAIR_FEATURE_DIM,
    CHEMBERTA_PCA_DIM,
    DESCRIPTOR_NAMES,
    ENRICHED_PAIR_FEATURE_DIM,
    MORGAN_NBITS,
    MORGAN_RADIUS,
    PAIR_FEATURE_DIM,
    DrugFeatures,
    combine_atc_pair_features,
    combine_embedding_pair_features,
    combine_enriched_pair_features,
    combine_pair_features,
    compute_drug_features,
    encode_atc_level1,
    feature_index_to_morgan_bit,
    featurize_pair,
    featurize_pairs_batch,
    nearest_train_tanimoto,
    sanitize_smiles,
    smiles_to_pyg_data,
    tanimoto_similarity,
)

WARFARIN = "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
SILDENAFIL = "CCCc1nn(C)c2c(=O)[nH]c(-c3cc(S(=O)(=O)N4CCN(C)CC4)ccc3OCC)nc12"
NITROGLYCERIN = "O=[N+]([O-])OCC(CO[N+](=O)[O-])O[N+](=O)[O-]"
IBUPROFEN = "CC(C)Cc1ccc(C(C)C(=O)O)cc1"
NAPROXEN = "COc1ccc2cc(C(C)C(=O)O)ccc2c1"


def test_exported_constants() -> None:
    """Exported feature dimension and descriptor constants match ADR-0002."""
    assert MORGAN_RADIUS == 2
    assert MORGAN_NBITS == 2048
    assert DESCRIPTOR_NAMES == ("MW", "LogP", "TPSA", "HBD", "HBA")
    assert ATOM_FEATURE_DIM == 31
    assert BOND_FEATURE_DIM == 6


class TestSanitizeSmiles:
    def test_canonicalizes_equivalent_smiles(self) -> None:
        assert sanitize_smiles("OCC") == sanitize_smiles("CCO")
        assert sanitize_smiles("C1=CC=CC=C1") == sanitize_smiles("c1ccccc1")

    def test_strips_salt_fragment(self) -> None:
        salted = f"{ASPIRIN}.[Na+]"
        assert sanitize_smiles(salted) == sanitize_smiles(ASPIRIN)

    @pytest.mark.parametrize("bad_smiles", ["not_a_smiles", "", "   ", "C1CC", "invalid[X"])
    def test_invalid_smiles_returns_none(self, bad_smiles: str) -> None:
        assert sanitize_smiles(bad_smiles) is None


class TestComputeDrugFeatures:
    def test_returns_expected_shapes_and_values(self) -> None:
        feat = compute_drug_features(ASPIRIN)
        assert isinstance(feat, DrugFeatures)
        assert feat.canonical_smiles == sanitize_smiles(ASPIRIN)
        assert feat.fingerprint.shape == (MORGAN_NBITS,)
        assert feat.fingerprint.dtype == np.float32
        assert set(np.unique(feat.fingerprint)).issubset({0.0, 1.0})
        assert feat.fingerprint.sum() > 0

        assert feat.descriptors.shape == (len(DESCRIPTOR_NAMES),)
        assert feat.descriptors.dtype == np.float32
        # Aspirin molecular weight is ~180.16 Da and has 1 H-bond donor
        assert np.isclose(feat.descriptors[0], 180.16, atol=0.1)
        assert feat.descriptors[3] == pytest.approx(1.0)

    def test_bit_info_valid_atom_indices_and_active_bits(self) -> None:
        feat = compute_drug_features(WARFARIN)
        mol = Chem.MolFromSmiles(feat.canonical_smiles)
        assert mol is not None
        num_atoms = mol.GetNumAtoms()

        active_bits = set(np.flatnonzero(feat.fingerprint > 0).tolist())
        assert active_bits == set(feat.bit_info.keys())
        assert len(active_bits) > 0

        for bit_idx, atom_radii in feat.bit_info.items():
            assert 0 <= bit_idx < MORGAN_NBITS
            assert len(atom_radii) > 0
            for atom_idx, radius in atom_radii:
                assert 0 <= atom_idx < num_atoms
                assert 0 <= radius <= MORGAN_RADIUS

        # Verify active bits map cleanly across all three fingerprint blocks
        sample_bit = next(iter(active_bits))
        assert feature_index_to_morgan_bit(sample_bit) == (sample_bit, "sum")
        assert feature_index_to_morgan_bit(MORGAN_NBITS + sample_bit) == (sample_bit, "abs_diff")
        assert feature_index_to_morgan_bit(2 * MORGAN_NBITS + sample_bit) == (sample_bit, "prod")

    def test_invalid_smiles_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Invalid SMILES"):
            compute_drug_features("not_a_valid_smiles")


class TestTanimotoAndPairFeatures:
    def test_tanimoto_similarity_edge_and_known_cases(self) -> None:
        zeros = np.zeros(8, dtype=np.float32)
        a = np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=np.float32)
        b = np.array([0, 1, 1, 1, 0, 0, 0, 0], dtype=np.float32)
        c = np.array([0, 0, 0, 1, 1, 0, 0, 0], dtype=np.float32)

        assert tanimoto_similarity(zeros, zeros) == 0.0
        assert tanimoto_similarity(a, a) == pytest.approx(1.0)
        assert tanimoto_similarity(a, c) == pytest.approx(0.0)
        assert tanimoto_similarity(a, b) == pytest.approx(0.5)
        assert tanimoto_similarity(a, b) == tanimoto_similarity(b, a)

    @pytest.mark.parametrize(
        ("smiles_a", "smiles_b"),
        [
            (WARFARIN, ASPIRIN),
            (SILDENAFIL, NITROGLYCERIN),
            (IBUPROFEN, NAPROXEN),
        ],
    )
    def test_exact_order_invariance(self, smiles_a: str, smiles_b: str) -> None:
        vec_ab = featurize_pair(smiles_a, smiles_b)
        vec_ba = featurize_pair(smiles_b, smiles_a)

        assert vec_ab.shape == (6155,)
        assert vec_ab.dtype == np.float32
        assert np.array_equal(vec_ab, vec_ba)

    def test_combine_pair_features_block_layout(self) -> None:
        feat_a = compute_drug_features(IBUPROFEN)
        feat_b = compute_drug_features(NAPROXEN)
        combined = combine_pair_features(feat_a, feat_b)

        n = MORGAN_NBITS
        assert combined.shape == (6155,)
        assert np.array_equal(combined[:n], feat_a.fingerprint + feat_b.fingerprint)
        assert np.array_equal(combined[n : 2 * n], np.abs(feat_a.fingerprint - feat_b.fingerprint))
        assert np.array_equal(combined[2 * n : 3 * n], feat_a.fingerprint * feat_b.fingerprint)
        expected_tan = tanimoto_similarity(feat_a.fingerprint, feat_b.fingerprint)
        assert combined[3 * n] == pytest.approx(expected_tan, abs=1e-6)
        assert np.array_equal(
            combined[3 * n + 1 : 3 * n + 6], feat_a.descriptors + feat_b.descriptors
        )
        assert np.array_equal(
            combined[3 * n + 6 : 3 * n + 11], np.abs(feat_a.descriptors - feat_b.descriptors)
        )

    def test_feature_index_to_morgan_bit_boundaries(self) -> None:
        assert feature_index_to_morgan_bit(-1) is None
        assert feature_index_to_morgan_bit(0) == (0, "sum")
        assert feature_index_to_morgan_bit(MORGAN_NBITS - 1) == (MORGAN_NBITS - 1, "sum")
        assert feature_index_to_morgan_bit(MORGAN_NBITS) == (0, "abs_diff")
        assert feature_index_to_morgan_bit(2 * MORGAN_NBITS - 1) == (MORGAN_NBITS - 1, "abs_diff")
        assert feature_index_to_morgan_bit(2 * MORGAN_NBITS) == (0, "prod")
        assert feature_index_to_morgan_bit(3 * MORGAN_NBITS - 1) == (MORGAN_NBITS - 1, "prod")
        assert feature_index_to_morgan_bit(3 * MORGAN_NBITS) is None  # Tanimoto
        assert feature_index_to_morgan_bit(6154) is None  # Descriptor
        assert feature_index_to_morgan_bit(9999) is None

    def test_featurize_pairs_batch_matches_individual_and_uses_cache(self) -> None:
        pairs = [
            (WARFARIN, ASPIRIN),
            (ASPIRIN, WARFARIN),
            (SILDENAFIL, NITROGLYCERIN),
            (IBUPROFEN, NAPROXEN),
        ]
        cache: dict[str, DrugFeatures] = {}
        batch = featurize_pairs_batch(pairs, feature_cache=cache)

        assert batch.shape == (len(pairs), 6155)
        assert batch.dtype == np.float32
        assert len(cache) >= 6

        for idx, (s1, s2) in enumerate(pairs):
            single = featurize_pair(s1, s2)
            assert np.array_equal(batch[idx], single)

        empty = featurize_pairs_batch([])
        assert empty.shape == (0, 6155)
        assert empty.dtype == np.float32


class TestSmilesToPygData:
    def test_tensor_shapes_and_undirected_edge_symmetry(self) -> None:
        data = smiles_to_pyg_data(ASPIRIN)
        mol = Chem.MolFromSmiles(sanitize_smiles(ASPIRIN) or "")
        assert mol is not None

        assert data.num_nodes == mol.GetNumAtoms()
        assert data.x.shape == (mol.GetNumAtoms(), ATOM_FEATURE_DIM)
        assert data.x.dtype == torch.float32
        assert torch.isfinite(data.x).all()

        num_bonds = mol.GetNumBonds()
        assert data.edge_index.shape == (2, 2 * num_bonds)
        assert data.edge_index.dtype == torch.long
        assert data.edge_attr.shape == (2 * num_bonds, BOND_FEATURE_DIM)
        assert data.edge_attr.dtype == torch.float32

        # Verify every directed edge (u, v) has matching reverse (v, u) with identical edge_attr
        edge_map: dict[tuple[int, int], torch.Tensor] = {}
        for col in range(data.edge_index.shape[1]):
            u = int(data.edge_index[0, col].item())
            v = int(data.edge_index[1, col].item())
            edge_map[(u, v)] = data.edge_attr[col]

        assert len(edge_map) == 2 * num_bonds
        for (u, v), attr in edge_map.items():
            assert (v, u) in edge_map
            assert torch.equal(attr, edge_map[(v, u)])

    @pytest.mark.parametrize("single_atom_smiles", ["C", "[Na+]", "O"])
    def test_single_atom_molecule_has_empty_edges(self, single_atom_smiles: str) -> None:
        data = smiles_to_pyg_data(single_atom_smiles)
        assert data.num_nodes == 1
        assert data.x.shape == (1, ATOM_FEATURE_DIM)
        assert data.x.dtype == torch.float32
        assert data.edge_index.shape == (2, 0)
        assert data.edge_index.dtype == torch.long
        assert data.edge_attr.shape == (0, BOND_FEATURE_DIM)
        assert data.edge_attr.dtype == torch.float32

    def test_diverse_atom_and_bond_types(self) -> None:
        # Chiral center, halogen, triple bond, formal charge, and "other" atom (B)
        smiles = "C#C[C@H](Br)[O-]"
        data = smiles_to_pyg_data(smiles)
        assert data.x.shape == (5, ATOM_FEATURE_DIM)
        assert data.edge_attr.shape == (8, BOND_FEATURE_DIM)
        assert torch.isfinite(data.x).all()
        assert torch.isfinite(data.edge_attr).all()
        # Triple bond one-hot slot (index 2) must be active for the C#C bond
        assert (data.edge_attr[:, 2] == 1.0).sum().item() == 2

    def test_invalid_smiles_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Invalid SMILES"):
            smiles_to_pyg_data("invalid_smiles_string")


class TestEnrichedFeaturesAndNearestTanimoto:
    def test_v2_constants_and_drug_features_defaults(self) -> None:
        assert len(ATC_LEVEL1_LETTERS) == 14
        assert ATC_PAIR_FEATURE_DIM == 47
        assert CHEMBERTA_PCA_DIM == 64
        assert CHEMBERTA_PAIR_FEATURE_DIM == 193
        assert PAIR_FEATURE_DIM == 6155
        assert ENRICHED_PAIR_FEATURE_DIM == 6395

        feat = compute_drug_features(ASPIRIN)
        assert feat.atc_codes == ()
        assert feat.chemberta_emb is None

    def test_encode_atc_level1(self) -> None:
        empty = encode_atc_level1([])
        assert empty.shape == (14,)
        assert empty.dtype == np.float32
        assert np.all(empty == 0.0)

        vec = encode_atc_level1([" b01aa03 ", "N02BA01", "B01AC06", "Z99XX00", ""])
        assert vec.shape == (14,)
        assert vec.dtype == np.float32
        assert vec.sum() == pytest.approx(2.0)
        assert vec[ATC_LEVEL1_LETTERS.index("B")] == 1.0
        assert vec[ATC_LEVEL1_LETTERS.index("N")] == 1.0

    def test_combine_atc_pair_features_symmetry_and_values(self) -> None:
        codes_a = ("B01AA03", "N02BA01")
        codes_b = ("B01AC06",)

        vec_ab = combine_atc_pair_features(codes_a, codes_b)
        vec_ba = combine_atc_pair_features(codes_b, codes_a)

        assert vec_ab.shape == (ATC_PAIR_FEATURE_DIM,)
        assert vec_ab.dtype == np.float32
        assert np.array_equal(vec_ab, vec_ba)

        # L1: {B, N} vs {B} -> 1/2
        # L2: {B01, N02} vs {B01} -> 1/2
        # L3: {B01A, N02B} vs {B01A} -> 1/2
        # L4: {B01AA, N02BA} vs {B01AC} -> 0/3
        # both_have_atc: 1.0
        assert vec_ab[-5] == pytest.approx(0.5)
        assert vec_ab[-4] == pytest.approx(0.5)
        assert vec_ab[-3] == pytest.approx(0.5)
        assert vec_ab[-2] == pytest.approx(0.0)
        assert vec_ab[-1] == pytest.approx(1.0)

        missing = combine_atc_pair_features(codes_a, ())
        assert missing[-1] == pytest.approx(0.0)
        assert np.array_equal(missing, combine_atc_pair_features((), codes_a))

    def test_combine_embedding_pair_features_symmetry_none_and_cosine(self) -> None:
        zeros = combine_embedding_pair_features(None, np.ones(CHEMBERTA_PCA_DIM, dtype=np.float32))
        assert zeros.shape == (CHEMBERTA_PAIR_FEATURE_DIM,)
        assert zeros.dtype == np.float32
        assert np.all(zeros == 0.0)

        rng = np.random.default_rng(42)
        emb_a = rng.normal(size=(CHEMBERTA_PCA_DIM,)).astype(np.float32)
        emb_b = rng.normal(size=(CHEMBERTA_PCA_DIM,)).astype(np.float32)
        vec_ab = combine_embedding_pair_features(emb_a, emb_b)
        vec_ba = combine_embedding_pair_features(emb_b, emb_a)
        assert vec_ab.shape == (CHEMBERTA_PAIR_FEATURE_DIM,)
        assert vec_ab.dtype == np.float32
        assert np.array_equal(vec_ab, vec_ba)

        same = combine_embedding_pair_features(emb_a, emb_a)
        assert same[-1] == pytest.approx(1.0, abs=1e-6)

        with pytest.raises(ValueError, match="Expected embeddings"):
            combine_embedding_pair_features(np.ones(4, dtype=np.float32), emb_b)

    def test_combine_enriched_pair_features_order_invariance_and_layout(self) -> None:
        rng = np.random.default_rng(42)
        feat_a = compute_drug_features(WARFARIN)
        feat_b = compute_drug_features(ASPIRIN)
        feat_a.atc_codes = ("B01AA03",)
        feat_b.atc_codes = ("B01AC06", "N02BA01")
        feat_a.chemberta_emb = rng.normal(size=(CHEMBERTA_PCA_DIM,)).astype(np.float32)
        feat_b.chemberta_emb = rng.normal(size=(CHEMBERTA_PCA_DIM,)).astype(np.float32)

        vec_ab = combine_enriched_pair_features(feat_a, feat_b)
        vec_ba = combine_enriched_pair_features(feat_b, feat_a)

        assert vec_ab.shape == (ENRICHED_PAIR_FEATURE_DIM,)
        assert vec_ab.dtype == np.float32
        assert np.array_equal(vec_ab, vec_ba)

        base = combine_pair_features(feat_a, feat_b)
        assert np.array_equal(vec_ab[:PAIR_FEATURE_DIM], base)
        assert np.array_equal(vec_ab[: 3 * MORGAN_NBITS], base[: 3 * MORGAN_NBITS])

    def test_nearest_train_tanimoto(self) -> None:
        query = compute_drug_features(IBUPROFEN).fingerprint
        empty_fps = np.empty((0, MORGAN_NBITS), dtype=np.float32)
        assert nearest_train_tanimoto(query, empty_fps) == (0.0, -1)

        train_fps = np.stack(
            [
                compute_drug_features(WARFARIN).fingerprint,
                compute_drug_features(NAPROXEN).fingerprint,
                compute_drug_features(SILDENAFIL).fingerprint,
            ],
            axis=0,
        )
        max_sim, best_idx = nearest_train_tanimoto(query, train_fps)
        expected_sims = [tanimoto_similarity(query, row) for row in train_fps]
        assert best_idx == int(np.argmax(expected_sims))
        assert max_sim == pytest.approx(max(expected_sims), abs=1e-9)

        exact_sim, exact_idx = nearest_train_tanimoto(train_fps[2], train_fps)
        assert exact_idx == 2
        assert exact_sim == pytest.approx(1.0, abs=1e-9)

        with pytest.raises(ValueError, match="Fingerprint width mismatch"):
            nearest_train_tanimoto(np.ones(8, dtype=np.float32), train_fps)
